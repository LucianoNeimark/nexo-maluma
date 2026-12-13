import assert from "node:assert/strict"
import {test} from "node:test"
import {Coordinator, CORPUS, REVISION, simulate} from "../../examples/product/cloud/coordinator.mjs"

const a="a".repeat(32), b="b".repeat(32)
const weights=x=>{
  const bytes=Buffer.alloc(65536*4)
  bytes.writeFloatLE(x)
  return bytes.toString("base64")
}
const nodes=(delay=2.5)=>[2.5,4].map(compute=>({observations:[{count:80,compute,total:compute+delay}]}))
const history=(sizes,values)=>values.map(correct=>({key:"80,80/"+sizes+":24",correct}))
const context=(params={})=>({
  splits:["80,80"],passes:1,previous:24,target:30,
  memory:[...history("80,80",[30,30]),...history("96,64",[28,28])],...params,
})

test("a repeated advantage can justify a small time premium, but never a score by itself",()=>{
  const speed=simulate(nodes())
  assert.deepEqual(speed.sizes,[96,64])
  const quality=simulate(nodes(),context())
  assert.deepEqual(quality.sizes,[80,80])
  const {choice,expected}=quality.forecast
  assert.equal(choice.reason,"quality")
  assert.equal(choice.expectedCorrect,30)
  assert.equal(choice.alternativeCorrect,28)
  assert.equal(expected,6.5)
  assert.equal(choice.alternativeSeconds,speed.forecast.expected)
  assert.ok(expected<=1.15*speed.forecast.expected)
  for(const changes of [
    {target:28},{previous:25},{passes:2},{splits:["88,72"]},
    {memory:context().memory.slice(1)},
    {memory:context().memory.slice(0,-1)},
    {memory:[...history("80,80",[28,32]),...history("96,64",[28,28])]},
    {memory:[...history("80,80",[29,29]),...history("96,64",[28,28])]},
    {memory:[...history("160,0",[40,40]),...history("96,64",[28,28])]},
  ]) assert.deepEqual(simulate(nodes(),context(changes)).sizes,speed.sizes)
  assert.deepEqual(simulate(nodes(1),context()).sizes,[96,64])
  const oneMore=[...history("80,80",[29,29]),...history("96,64",[28,28])]
  assert.deepEqual(simulate(nodes(),context({memory:oneMore,target:29})).sizes,[80,80])
})

async function team() {
  let value, etag=0, clock=1800000000000
  const store={
    async load(){return {value:structuredClone(value),etag}},
    async save(state,expected){
      if(expected!==etag) return false
      value=structuredClone(state)
      etag++
      return true
    },
  }
  const instance=()=>new Coordinator(store,Buffer.alloc(32,23),()=>clock)
  const main=instance()
  const owner=(op,data={})=>main.request(main.ownerKey(),{op,...data})
  const {code}=await owner("invite")
  const ask=(op,id,body={})=>instance().request(code,{op,id,...body})
  const poll=async(id,heartbeat=true)=>(await ask("poll",id,{revision:REVISION,corpus:CORPUS,heartbeat})).job
  const send=(id,t,data,seconds=1)=>ask("result",id,{lease:t.lease,loss:.7,seconds,...data})
  const beat=(id,t)=>ask("heartbeat",id,{lease:t.lease})
  const advance=ms=>{clock+=ms}
  await poll(a);await poll(b)
  await owner("start",{rounds:3})
  await send(a,await poll(a),{correct:13})
  let first=await poll(a),second=await poll(b)
  advance(2000)
  await send(a,first,{adapter:weights(1)})
  await send(b,second,{adapter:weights(1)})
  await send(a,await poll(a),{correct:24})
  first=await poll(a)
  second=await poll(b)
  advance(2000)
  await send(a,first,{adapter:weights(1)})
  return {advance,poll,owner,send,beat,ask,lost:second}
}

test("a late round with two missed pulses can recover early and fence the other result",async()=>{
  const {advance,poll,owner,send,beat,lost}=await team()
  advance(6999)
  assert.equal(await poll(a),null)
  advance(1)
  const copy=await poll(a)
  assert.deepEqual(copy.indices,lost.indices)
  assert.equal((await poll(a)).lease,copy.lease)
  assert.equal((await poll(b)).lease,lost.lease)
  assert.notEqual(copy.lease,lost.lease)
  assert.equal((await owner("state")).nodes.filter(n=>n.busy).length,2)
  await assert.rejects(send(a,copy,{adapter:"bad"}),{status:400})
  await beat(a,copy)
  await send(a,copy,{adapter:weights(3)})
  await assert.rejects(send(b,lost,{adapter:weights(5)}),{status:409})
  await assert.rejects(beat(b,lost),{status:409})
  assert.equal((await send(a,copy,{adapter:weights(3)})).duplicate,true)
  const evaluation=await poll(a)
  assert.equal(Buffer.from(evaluation.adapter,"base64").readFloatLE(),2)
  await send(a,evaluation,{correct:30})
  const s=await owner("state")
  const h=s.history[2]
  assert.deepEqual([h.samples,h.parts,h.attempts,h.reassigned,h.recoverySeconds,h.earlyRescue],[160,2,3,1,9,true])
  assert.equal(s.forecasts[0].interrupted,true)
  assert.deepEqual(s.forecasts.at(-1).sizes,[160])
})

test("a live heartbeat prevents a rescue even if compute exceeds the prediction",async()=>{
  const {advance,poll,beat,lost}=await team()
  for(let i=0;i<6;i++) {
    advance(4000)
    await beat(b,lost)
    assert.equal(await poll(a),null)
  }
})

test("a slow original can still win and an idle legacy client cannot start a backup",async()=>{
  const {advance,poll,send,owner,lost}=await team()
  advance(8000)
  assert.equal(await poll(a,false),null)
  const copy=await poll(a)
  await send(b,lost,{adapter:weights(3)})
  await assert.rejects(send(a,copy,{adapter:weights(5)}),{status:409})
  const evaluation=await poll(b)
  assert.equal(Buffer.from(evaluation.adapter,"base64").readFloatLE(),2)
  await send(b,evaluation,{correct:28})
  assert.equal((await owner("state")).history[2].reassigned,0)
})

test("the backup survives expiration of the original and its own lease can be revoked",async()=>{
  const {advance,poll,send,owner,beat,lost}=await team()
  advance(8000)
  const copy=await poll(a)
  advance(7000)
  await beat(a,copy)
  assert.equal((await poll(a)).lease,copy.lease)
  await assert.rejects(send(b,lost,{adapter:weights(5)}),{status:409})
  await owner("revoke")
  await assert.rejects(send(a,copy,{adapter:weights(3)}),{status:403})
  assert.ok((await owner("state")).queued)
})

test("simultaneous valid results on two cold instances commit one update",async()=>{
  const {advance,poll,send,lost}=await team()
  advance(8000)
  const copy=await poll(a)
  const race=await Promise.allSettled([
    send(a,copy,{adapter:weights(3)}),send(b,lost,{adapter:weights(5)}),
  ])
  assert.equal(race.filter(r=>r.status==="fulfilled").length,1)
  assert.equal(race.find(r=>r.status==="rejected").reason.status,409)
  const evaluation=await poll(a)
  assert.equal(Buffer.from(evaluation.adapter,"base64").readFloatLE(),race[0].status==="fulfilled"?2:3)
})

test("one delivery delay should not shift work to a similarly fast Mac without confirmation",()=>{
  const group=[[3.458,5.727],[3.386,4.676]].map(([compute,total])=>({
    observations:[{count:80,compute,total}],
  }))
  const empty=context({memory:[]})
  assert.deepEqual(simulate(group).sizes,[64,96])
  const probe=simulate(group,empty)
  assert.deepEqual(probe.sizes,[80,80])
  assert.equal(probe.forecast.expected,probe.forecast.equal)
  assert.equal(probe.forecast.choice.confirmDelay,true)
  for(const node of group) node.observations.push({...node.observations[0]})
  assert.deepEqual(simulate(group,empty).sizes,[64,96])
  assert.deepEqual(simulate(nodes(),empty).sizes,[96,64])
})

test("after a helper leaves, the original may still finish without counting a transfer",async()=>{
  const {advance,poll,send,owner,lost,ask}=await team()
  advance(8000)
  const copy=await poll(a)
  await ask("leave",a)
  await assert.rejects(send(a,copy,{adapter:weights(3)}),{status:409})
  await send(b,lost,{adapter:weights(5)})
  await send(b,await poll(b),{correct:26})
  assert.equal((await owner("state")).history[2].reassigned,0)
})
