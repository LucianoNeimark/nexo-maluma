import {test} from "node:test"
import assert from "node:assert/strict"
import {Coordinator,REVISION,simulate} from "../../examples/product/cloud/coordinator.mjs"

const a="a".repeat(32), b="b".repeat(32)
const adapter=Buffer.alloc(65536*4).toString("base64")
async function setup() {
  let now=1800000000000, state, etag=0
  const service=new Coordinator({
    async load(){return {value:structuredClone(state),etag}},
    async save(s,version){
      if(version!==etag) return false
      state=structuredClone(s)
      etag++
      return true
    }
  },Buffer.alloc(32,8),()=>now)
  const owner=(op,extra)=>service.request(service.ownerKey(),{op,...extra})
  const {code,expires}=await owner("invite")
  const worker=(op,id,extra)=>service.request(code,{op,id,...extra})
  const poll=async(id,heartbeat=true)=>(await worker("poll",id,{heartbeat,revision:REVISION})).job
  const beat=(id,job)=>worker("heartbeat",id,{lease:job.lease})
  const send=(id,job,data)=>worker("result",id,{lease:job.lease,loss:.3,seconds:1,...data})
  await poll(a);await poll(b)
  const {run}=await owner("start",{rounds:2})
  return {owner,worker,poll,beat,send,run,expires,advance:ms=>{now+=ms}}
}

test("silence after a pulse requeues exactly the missing indices and fences stale writes",async()=>{
  const {poll,send,advance,beat,owner}=await setup()
  await send(a,await poll(a),{correct:13})
  const done=await poll(a), lost=await poll(b)
  assert.equal(lost.pulse,4)
  advance(4000)
  await send(a,done,{adapter})
  await beat(b,lost)
  advance(15999)
  assert.equal(await poll(a),null)
  advance(1)
  const retry=await poll(a)
  assert.deepEqual(retry.indices,lost.indices)
  assert.notEqual(retry.lease,lost.lease)
  assert.equal(new Set([...done.indices,...retry.indices]).size,160)
  await assert.rejects(beat(b,lost),{status:409})
  await assert.rejects(beat(b,retry),{status:409})
  await assert.rejects(send(b,lost,{adapter}),{status:409})
  const results=await Promise.allSettled([send(a,retry,{adapter}),send(a,retry,{adapter})])
  assert.equal(results.filter(r=>r.status==="fulfilled").length,1)
  assert.equal(results.find(r=>r.status==="rejected").reason.status,409)
  await send(a,await poll(a),{correct:23})
  const s=await owner("state")
  const h=s.history[1]
  assert.deepEqual([h.samples,h.parts,h.attempts,h.reassigned,h.recoverySeconds],[160,2,3,1,16])
  assert.deepEqual(h.measurements.map(m=>[m.extra,m.peers]),[[false,2],[true,1]])
  assert.equal(s.nodes[1].online,false)
  assert.deepEqual(s.forecasts[0].sizes,[160])
  assert.equal(s.forecasts[0].expected,5)
})

test("a healthy worker can renew a long evaluation up to the absolute deadline",async()=>{
  const {advance,poll,beat,send}=await setup()
  const job=await poll(a)
  for(let i=1;i<30;i++){
    advance(4000)
    await beat(a,job)
    assert.equal(await poll(b),null)
  }
  advance(4000)
  await assert.rejects(beat(a,job),{status:409})
  const fresh=await poll(b)
  assert.equal(fresh.kind,"evaluate")
  await assert.rejects(send(a,job,{correct:13}),{status:409})
  await send(b,fresh,{correct:14})
})

test("legacy leases are preserved and a graceful departure frees a task immediately",async()=>{
  const {advance,poll,beat,worker}=await setup()
  const job=await poll(a,false)
  assert.ok(!Object.hasOwn(job,"pulse"))
  advance(119999)
  assert.equal(await poll(b),null)
  await assert.rejects(beat(a,job),{status:409})
  await worker("leave",a)
  assert.equal((await poll(b)).kind,"evaluate")
})

test("cleanup cannot revoke a changed invitation or stop a different run",async()=>{
  const {owner,expires,run,advance}=await setup()
  await assert.rejects(owner("stop",{ifRun:null,ifInviteUntil:expires}),{status:409})
  advance(1000)
  const next=await owner("invite",{ifRun:run,ifInviteUntil:expires})
  await assert.rejects(owner("revoke",{ifRun:run,ifInviteUntil:expires}),{status:409})
  assert.equal((await owner("state")).inviteUntil,next.expires)
  assert.equal((await owner("stop",{ifRun:run,ifInviteUntil:next.expires})).status,"stopped")
})

const node=(times,delays=[])=>({observations:times.map((compute,i)=>({
  count:80,compute,total:compute+(delays[i]??1)
}))})

test("startup cost fades and an isolated delivery stall does not drive the next split",()=>{
  assert.equal(simulate([node([5,1])]).forecast.expected,3)
  const spike=node([1,1,1,1],[1,1,1,9])
  const {sizes,forecast}=simulate([spike,node([1,1,1,1])])
  assert.deepEqual(sizes,[80,80])
  assert.ok(forecast.expected<2.1)
  assert.equal(simulate([node([1,1,1,1],[1,1,4,4])]).forecast.expected,6)
})

test("reduce work on the first compute slowdown and adapt to a persistent one",()=>{
  const steady=node([1,1,1,1])
  assert.ok(simulate([node([1,1,1,3]),steady]).sizes[0]<80)
  assert.equal(simulate([node([1,1,1,3,3])]).forecast.expected,7)
  assert.equal(simulate([node([1,1,1,3,1])]).forecast.expected<3.1,true)
})

test("only an unchanged input range can reuse cached MLX work",()=>{
  const a={cache:{start:0,count:80},observations:[
    {count:80,compute:3,total:4,cached:false,peers:2},
    {count:80,compute:1,total:2,cached:true,peers:2},
  ]}
  const b=node([1])
  assert.equal(simulate([a,b]).forecast.equal,2)
  assert.equal(simulate([b,a]).forecast.equal,4)
  assert.equal(simulate([a]).forecast.expected,7)
  a.observations.push({count:80,compute:2,total:8,cached:false,peers:1,extra:true})
  assert.equal(simulate([a]).forecast.expected,5)
})

test("the receipt preserves acceptance order across multiple replacements",async()=>{
  const {poll,send,worker,owner}=await setup()
  const c="c".repeat(32)
  const base=await poll(a)
  await poll(c)
  await send(a,base,{correct:12})
  const first=await poll(a), second=await poll(b), third=await poll(c)
  await send(a,first,{adapter,seconds:1})
  await worker("leave",c)
  const retryC=await poll(a)
  assert.deepEqual(retryC.indices,third.indices)
  await send(a,retryC,{adapter,seconds:2})
  await worker("leave",b)
  const retryB=await poll(a)
  assert.deepEqual(retryB.indices,second.indices)
  await send(a,retryB,{adapter,seconds:3})
  await send(a,await poll(a),{correct:20})
  const receipt=(await owner("state")).history[1]
  assert.equal(receipt.reassigned,2)
  assert.deepEqual(receipt.measurements.map(m=>m.compute),[1,2,3])
})

test("same-millisecond invitation changes fence old cleanup, including revoke and reissue",async()=>{
  const {owner,expires}=await setup()
  const next=await owner("invite")
  await assert.rejects(owner("revoke",{ifInviteUntil:expires}),{status:409})
  await owner("revoke",{ifInviteUntil:next.expires})
  const last=await owner("invite")
  await assert.rejects(owner("revoke",{ifInviteUntil:next.expires}),{status:409})
  assert.equal((await owner("state")).inviteUntil,last.expires)
})
