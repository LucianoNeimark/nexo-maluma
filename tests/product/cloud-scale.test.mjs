// Real coordinator with isolated conditional storage and deterministic tensor inputs.
// No deployment, Vercel credentials, network, or MLX required.
import {test} from "node:test"
import assert from "node:assert/strict"
import {Coordinator,REVISION,CORPUS} from "../../examples/product/cloud/coordinator.mjs"

const ids=Array.from({length:21}, (_,i)=>i.toString(16).padStart(32,"0"))
const weights=n=>{
  const word=Buffer.alloc(4)
  word.writeFloatLE(n)
  return Buffer.alloc(65536*4,word).toString("base64")
}
const response=(id,job,fields)=>({op:"result",id,lease:job.lease,seconds:1,loss:.25,...fields})
const work=async(count,instances=1)=>{
  let now=1800000000000
  const store={
    json:"",version:0,conflicts:0,
    async load() {return {value:this.json ? JSON.parse(this.json) : null,etag:this.version}},
    async save(s,etag) {
      if(etag!==this.version) {this.conflicts++;return false}
      this.json=JSON.stringify(s)
      this.version++
      return true
    }
  }
  const reset=()=>Array.from({length:instances},()=>new Coordinator(store,Buffer.alloc(32,4),()=>now))
  let cluster=reset()
  const owner=(op,params={})=>cluster[0].request(cluster[0].ownerKey(),{op,...params})
  const {code}=await owner("invite")
  const send=b=>cluster[Number.parseInt(b.id,16)%instances].request(code,b)
  const poll=async(id,overrides={})=>(await send({op:"poll",id,revision:REVISION,corpus:CORPUS,...overrides})).job
  const start=async()=>{
    await owner("start",{rounds:1})
    const job=await poll(ids[0])
    assert.equal(job.kind,"evaluate")
    await send(response(ids[0],job,{correct:12}))
  }
  await Promise.all(ids.slice(0,count).map(n=>poll(n)))
  return {store,owner,send,poll,start,advance:t=>{now+=t},restart:()=>{cluster=reset()}}
}

test("20 nodes share 160 examples, 21st waits, and one batch of concurrent reports is one write",async t=>{
  const {owner,poll,start,store,send,restart}=await work(20)
  assert.equal(store.version,2)
  await assert.rejects(poll(ids[20]),{status:409})
  await start()
  const jobs=await Promise.all(ids.slice(0,20).map(n=>poll(n)))
  assert.ok(jobs.every(job=>job.indices.length===8 && job.revision===REVISION))
  for(const j of jobs) assert.deepEqual(j.corpus,CORPUS)
  assert.deepEqual(jobs.flatMap(j=>j.indices).sort((a,b)=>a-b),Array.from({length:160},(_,i)=>i))
  const packets=jobs.map((j,i)=>response(ids[i],j,{adapter:weights(i+1)}))
  // Invalid packets in the same CAS group cannot consume a lease or poison the sum.
  const writes=store.version
  const bad=assert.rejects(send({...packets[0],adapter:weights(NaN)}),{status:400})
  const receipts=await Promise.all(packets.slice(0,19).map(send))
  await bad
  assert.ok(receipts.every(r=>r.accepted && !r.duplicate))
  assert.equal(store.version,writes+1)
  assert.ok(Buffer.byteLength(store.json)<730000)
  const mid=await owner("state")
  assert.deepEqual([mid.capacity,mid.verifiedNodes,mid.done,mid.completedExamples],[20,20,19,152])
  assert.ok(!JSON.stringify(mid).includes("partial"))
  t.diagnostic("19 accepted adapters · "+Buffer.byteLength(store.json)+" bytes including metadata")
  restart()
  const [last,duplicate]=await Promise.all([send(packets[19]),send(packets[19])])
  assert.deepEqual(last,{accepted:true})
  assert.deepEqual(duplicate,{accepted:true,duplicate:true})
  await assert.rejects(send({...packets[19],adapter:weights(99)}),{status:409})
  const evaluate=await poll(ids[0])
  assert.equal(evaluate.adapter===weights(10.5),true)
  assert.equal((await owner("state")).completedExamples,160)
  await send(response(ids[0],evaluate,{correct:30}))
  assert.ok((await owner("download")).equals(Buffer.from(weights(10.5),"base64")))
})

test("racing cold coordinators agree even after a withdrawal and a late result",async t=>{
  const {poll,send,store,start,owner}=await work(20,20)
  await start()
  const jobs=await Promise.all(ids.slice(0,20).map(n=>poll(n)))
  await send({op:"leave",id:ids[0]})
  const replacement=await poll(ids[20])
  assert.deepEqual(replacement.indices,jobs[0].indices)
  assert.notEqual(replacement.lease,jobs[0].lease)
  await assert.rejects(send(response(ids[0],jobs[0],{adapter:weights(500)})),{status:409})
  const results=jobs.slice(1).map((j,i)=>response(ids[i+1],j,{adapter:weights(i+2)}))
  results.push(response(ids[20],replacement,{adapter:weights(1)}))
  await Promise.all(results.map(send))
  assert.ok(store.conflicts>0)
  assert.equal((await owner("state")).released,1)
  assert.ok((await poll(ids[12])).adapter===weights(10.5))
  t.diagnostic("20 instances · "+store.conflicts+" conditional write conflicts recovered")
})

test("mismatched corpus is rejected before leasing and a legacy node remains compatible",async()=>{
  const {owner,poll,send,store}=await work(0)
  const before=store.version
  for(const wrong of [null,{}, {train:CORPUS.train}, {...CORPUS,eval:"wrong"}, {...CORPUS,extra:true}])
    await assert.rejects(poll(ids[0],{corpus:wrong}),{status:422})
  assert.equal(store.version,before)
  await send({op:"poll",id:ids[0],revision:REVISION})
  await poll(ids[1])
  const state=await owner("state")
  assert.deepEqual([state.nodes.length,state.verifiedNodes],[2,1])
})

test("late join can split only unsent work and the reported plan still covers the full round",async()=>{
  const {start,poll,send,owner}=await work(2)
  await start()
  const first=await poll(ids[0])
  const second=await poll(ids[2])
  assert.equal(second.indices.length,40)
  const third=await poll(ids[1])
  assert.equal(third.indices.length,40)
  assert.deepEqual(await poll(ids[0]),first)
  assert.equal(await poll(ids[3]),null)
  const rows=[...first.indices,...second.indices,...third.indices]
  assert.equal(new Set(rows).size,160)
  assert.equal(rows.length,160)
  await send(response(ids[0],first,{adapter:weights(2)}))
  await send(response(ids[2],second,{adapter:weights(4)}))
  await send(response(ids[1],third,{adapter:weights(8)}))
  assert.ok((await poll(ids[1])).adapter===weights(4))
  assert.equal((await owner("state")).completedExamples,160)
})

test("roll forward v1 mid-round without replaying prior accepted work",async()=>{
  const {store,poll,send,start,owner,restart}=await work(3)
  await start()
  const jobs=await Promise.all(ids.slice(0,3).map(n=>poll(n)))
  const legacy=JSON.parse(store.json)
  legacy.version=1
  delete legacy.partial
  Object.assign(legacy.tasks[0],{lease:null,update:weights(2)})
  store.json=JSON.stringify(legacy)
  restart()
  await send(response(ids[1],jobs[1],{adapter:weights(4)}))
  assert.equal((await owner("state")).completedExamples,112)
  assert.equal(JSON.parse(store.json).version,2)
  await send(response(ids[2],jobs[2],{adapter:weights(6)}))
  const evalJob=await poll(ids[0])
  assert.ok(evalJob.adapter===weights((2*56+4*56+6*48)/160))
  assert.equal(JSON.parse(store.json).partial,null)
})

test("small partitions can reuse cached compute while aggregation remains per example",async()=>{
  for(const [count,expected] of [[6,1],[10,2],[19,2],[20,5]]) {
    const {poll,owner,send}=await work(0)
    const group=ids.slice(0,count)
    const request=id=>poll(id,{maxPasses:5})
    await Promise.all(group.map(request))
    await owner("start",{rounds:1,optimize:true})
    await send(response(ids[0],await request(ids[0]),{correct:12}))
    const jobs=await Promise.all(group.map(request))
    assert.equal((await owner("state")).passes,expected)
    assert.ok(jobs.every(j=>(j.passes??1)===expected))
    const updates=jobs.map((j,i)=>response(group[i],j,{passes:expected,adapter:weights(i+1)}))
    if(expected>1) await assert.rejects(send({...updates[0],passes:1}),{status:422})
    await Promise.all(updates.map(send))
    const evaluation=await request(ids[0])
    const average=jobs.reduce((acc,j,i)=>acc+(i+1)*j.indices.length,0)/160
    assert.ok(evaluation.adapter===weights(average))
    assert.equal(evaluation.passes,undefined)
    assert.equal((await owner("state")).completedExamples,160)
  }
})

test("legacy replacement can finish a repeated job without reporting unsupported work",async()=>{
  const {poll,send,owner}=await work(0)
  const group=ids.slice(0,20)
  await Promise.all(group.map(n=>poll(n,{maxPasses:5})))
  await owner("start",{rounds:1,optimize:true})
  await send(response(ids[0],await poll(ids[0],{maxPasses:5}),{correct:11}))
  const original=await poll(ids[1],{maxPasses:5})
  assert.equal(original.passes,5)
  await send({op:"leave",id:ids[1]})
  const retry=await poll(ids[20])
  assert.deepEqual(retry.indices,original.indices)
  assert.equal(retry.passes,undefined)
  await send(response(ids[20],retry,{adapter:weights(1)}))
  assert.ok((await owner("state")).mixed)
})

test("interruption and revocation retain only committed work until an explicit stop",async()=>{
  const {poll,start,send,store,owner}=await work(3)
  await start()
  const job=await poll(ids[0])
  await send(response(ids[0],job,{adapter:weights(.2)}))
  assert.ok(JSON.parse(store.json).partial)
  const state=await owner("revoke")
  assert.equal(state.completedExamples,job.indices.length)
  assert.ok(state.queued)
  await assert.rejects(poll(ids[0]),{status:403})
  await owner("stop")
  const snapshot=JSON.parse(store.json)
  assert.equal(snapshot.partial,null)
  assert.equal(snapshot.tasks.length,0)
})
