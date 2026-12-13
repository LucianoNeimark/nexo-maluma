import {test} from "node:test"
import assert from "node:assert/strict"
import {Coordinator,REVISION,simulate} from "../../examples/product/cloud/coordinator.mjs"

const a="1".repeat(32), b="2".repeat(32)
function update(k) {
  const value=Buffer.alloc(4)
  value.writeFloatLE(k)
  return Buffer.alloc(4*65536,value).toString("base64")
}

async function team() {
  let now=1_800_000_000_000, value=null, etag=null
  const storage={
    async load() {return {value:structuredClone(value),etag}},
    async save(v,version) {
      assert.equal(version,etag)
      value=structuredClone(v)
      etag=String(Number(etag)+1)
      return true
    }
  }
  const service=new Coordinator(storage,Buffer.alloc(32,7),()=>now)
  const owner=(op,extra={})=>service.request(service.ownerKey(),{op,...extra})
  const {code}=await owner("invite")
  const ask=(op,id,extra={})=>service.request(code,{op,id,...extra})
  const poll=async id=>(await ask("poll",id,{revision:REVISION})).job
  const send=(id,t,packet)=>ask("result",id,{lease:t.lease,seconds:1,loss:.25,...packet})
  return {owner,poll,send,ask,advance:seconds=>{now+=seconds*1000}}
}

test("compares complete MLX batches and avoids forecasting unseen workers",()=>{
  const measured=compute=>({observations:[{count:80,compute,total:compute+.4}]})
  const cold=simulate([{},measured(2)])
  assert.deepEqual(cold,{sizes:[80,80],forecast:null})
  const warm=simulate([measured(1),measured(3)])
  assert.ok(warm.sizes[0]>80 && warm.sizes[0]<=104)
  assert.equal(warm.forecast.candidates,19)
  assert.ok(warm.forecast.expected<warm.forecast.equal)
  const same=simulate(Array.from({length:4},()=>measured(2)))
  assert.deepEqual(same.sizes,[40,40,40,40])
  assert.equal(same.forecast.candidates,969)
})

test("expired tasks move, late submissions and invalid weights cannot corrupt accepted work",async()=>{
  const {owner,poll,send,advance}=await team()
  await poll(a); await poll(b)
  await owner("start",{rounds:2,target:34})
  await send(a,await poll(a),{correct:12})
  const first=await poll(a), lost=await poll(b)
  assert.deepEqual([first.indices.length,lost.indices.length],[80,80])
  assert.equal(new Set([...first.indices,...lost.indices]).size,160)
  await assert.rejects(send(a,first,{adapter:update(NaN)}),{status:400})
  await send(a,first,{adapter:update(.25)})
  advance(121)
  const reassigned=await poll(a)
  assert.notEqual(reassigned.lease,lost.lease)
  assert.deepEqual(reassigned.indices,lost.indices)
  await assert.rejects(send(b,lost,{adapter:update(.1)}),{status:409})
  await send(a,reassigned,{adapter:update(.75)})
  const val=await poll(a)
  assert.equal(Buffer.from(val.adapter,"base64").readFloatLE(),.5)
  await send(a,val,{correct:35})
  assert.equal((await owner("state")).reason,"goal")
  advance(3601)
  await assert.rejects(poll(a),{status:403})
})

test("stores a forecast before dispatch, preserves the best adapter and uses only past scores",async()=>{
  const {owner,poll,send,advance}=await team()
  for(let run=0;run<3;run++) {
    await owner("start",{rounds:2,target:40})
    await send(a,await poll(a),{correct:14})
    advance(2)
    await send(a,await poll(a),{adapter:update(.1)})
    await send(a,await poll(a),{correct:28})
    const plan=await owner("state")
    const forecast=plan.forecasts.at(-1)
    assert.equal(forecast.round,2)
    if(run===0) assert.equal(forecast.expected,2)
    assert.equal(forecast.actual,null)
    assert.equal(plan.history[1].next?.expected,run===2?26:undefined)
    advance(3)
    await send(a,await poll(a),{adapter:update(.3)})
    await send(a,await poll(a),{correct:run===2?25:26})
    const state=await owner("state")
    assert.equal(state.bestRound,1)
    assert.equal(state.forecasts.at(-1).expected,forecast.expected)
    assert.equal(state.forecasts.at(-1).actual,3)
    assert.equal(state.history[2].forecast?.expected,run===2?26:undefined)
    assert.ok(!JSON.stringify(state).includes(update(.1)))
    assert.equal((await owner("download")).toString("base64"),update(.1))
  }
  assert.equal((await poll(b)),null)
})
