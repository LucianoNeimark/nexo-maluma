import { test } from "node:test"
import assert from "node:assert/strict"
import {
  allocation, simulate, profile, even, EXAMPLES, BATCH, MAX_NODES
} from "../../examples/product/cloud/allocation.mjs"

const measured = (...units) => ({
  observations: units.map(compute => ({count:8, compute, total:compute}))
})

// Exhaustive placement oracle from c88ac05. Hold measured profiles constant
// and compare every positive composition in the original traversal order.
function oracle(nodes) {
  const n = nodes.length
  const profiles = nodes.map(node => profile(node,n))
  function time(sizes, withRisk=false) {
    let start=0, longest=0
    for(const [i,p] of profiles.entries()) {
      const count=sizes[i]
      const cost=p.cache?.start===start && p.cache.count===count ? p.warm : p.cold
      const expected=p.overhead+cost.unit*count/8
      const margin=withRisk ? p.jitter+cost.spread*count/8 : 0
      longest=Math.max(longest,expected+margin)
      start+=count
    }
    return longest
  }
  const risk = sizes => time(sizes,true)
  const equal = nodes.map((_,i) => 8*(Math.floor(20/n) + Number(i < 20%n)))
  const baseline = time(equal)
  let sizes = equal, best = risk(equal), candidates = 0
  function check(prefix, left) {
    if (prefix.length < n-1) {
      const remaining = n-1-prefix.length
      for (let k=1; k<=left-remaining; k++) check([...prefix,8*k], left-k)
      return
    }
    const split = [...prefix,8*left]
    candidates++
    if (Math.max(...split) > 8*Math.ceil(25/n) || risk(split) >= best || time(split) >= baseline) return
    best = risk(split)
    sizes = split
  }
  check([],20)
  if (time(sizes) > .95*baseline) sizes = equal
  return {sizes, forecast:{expected:time(sizes), equal:baseline, candidates,
    actual:null, sizes, interrupted:false}}
}

test("mixed history including partial batches matches the exhaustive small-team oracle", () => {
  let seed = 2026
  const draw = upper => {
    seed = (Math.imul(seed,1664525) + 1013904223) >>> 0
    return Math.floor(upper * seed / 2**32)
  }
  for (let trial=0; trial<240; trial++) {
    const n = 1+trial%5
    let start = 0
    const nodes = Array.from({length:n}, (_,i) => {
      const count = even(n)[i]
      const cache = draw(3) ? {start,count} : {start:draw(13)*8,count:(1+draw(7))*8}
      start += count
      return {cache:draw(4) ? cache : null,
        observations:Array.from({length:1+draw(5)}, () => {
          const count = 1+draw(160), compute = (1+draw(200))/100 * Math.ceil(count/8)
          return {count, compute, total:compute+(draw(10) ? draw(50)/100 : 24),
            cached:!!draw(2), peers:draw(2) ? n : n+1, extra:!draw(5)}
        })}
    })
    const before = structuredClone(nodes)
    assert.deepEqual(simulate(nodes), oracle(nodes))
    assert.deepEqual(nodes, before)
  }
})

test("declines unknown timing histories, even when a legacy speed is present", () => {
  assert.equal(profile({}), null)
  assert.equal(profile({observations:[]}), null)
  assert.deepEqual(simulate([measured(1), {speed:50}, measured(9)]), {
    sizes:[56,56,48], forecast:null
  })
  assert.deepEqual(profile({observations:[{count:9, compute:6, total:8}]}),
                   {cold:{unit:3,spread:0}, warm:{unit:3,spread:0}, cache:undefined, overhead:2, jitter:0})
})

test("warm prefix requires both matching offset and size, even beyond a cold miss", () => {
  const second = measured(4,1)
  second.observations[1].cached=true
  second.cache={start:64,count:96}
  assert.deepEqual(allocation([measured(1),second]),[64,96])
  second.cache.start=56
  assert.deepEqual(allocation([measured(1),second]),[104,56])
  second.cache={start:80,count:80}
  assert.deepEqual(allocation([measured(1),second]),[80,80])
})

test("profile separates peer contention and warm compute from extra dispatch delay", () => {
  const observations = [
    {count:8,compute:3,total:4,peers:2},
    {count:8,compute:6,total:7,peers:3},
    {count:8,compute:1,total:101,peers:2,cached:true,extra:true},
  ]
  const cache={start:8,count:8}
  assert.deepEqual(profile({observations,cache},2),
    {cold:{unit:3,spread:0},warm:{unit:1,spread:0},overhead:1,jitter:0,cache})
  assert.equal(profile({observations},3).cold.unit,6)
})

test("isolated compute spikes are hedged, corroborated shifts replace old timing", () => {
  const isolated=profile(measured(1,1,1,10)).cold
  assert.ok(isolated.unit>5 && isolated.unit<6)
  assert.equal(isolated.unit+isolated.spread,10)
  assert.deepEqual(profile(measured(1,1,1,10,10)).cold,{unit:10,spread:0})
  assert.deepEqual(profile(measured(9,1)).cold,{unit:1,spread:0})
  const stalled=measured(1,1,1,1,1)
  stalled.observations.at(-1).total=1000
  assert.equal(profile(stalled).overhead,0)
})

test("both bottleneck constraints and the post-selection noise guard are binding", () => {
  // Risk alone would select a candidate slower than the baseline.
  assert.deepEqual(allocation([measured(1), measured(2), measured(1,4)]), [72,56,32])
  // The risk winner improves expected time from 14 to 13.53, less than 5%.
  assert.deepEqual(allocation([measured(1), measured(3,1,2), measured(2,1,2)]), [56,56,48])
  // A gain exactly at the threshold is retained.
  const slow = {observations:[{count:8, compute:.5, total:25.5}]}
  assert.deepEqual(allocation([measured(.5), slow]), [104,56])
})

test("mandatory slow first block sets the optimum and ties favor later workers", () => {
  const nodes = Array.from({length:12},(_,i)=>measured(i ? 1 : 10))
  assert.deepEqual(allocation(nodes), [...Array(8).fill(8), ...Array(4).fill(24)])
  assert.equal(simulate(nodes).forecast.candidates, 75582)
})

test("every team size assigns exactly 160 rows with the cap and one batch minimum", () => {
  assert.deepEqual([MAX_NODES, EXAMPLES, BATCH], [20,160,8])
  for(let n=1; n<=20; n++) {
    const nodes = Array.from({length:n},(_,i)=>measured(i+1))
    const result = simulate(nodes)
    assert.equal(result.sizes.length,n)
    assert.equal(result.sizes.reduce((a,b)=>a+b),160)
    assert.ok(result.sizes.every(k=>k%8===0 && k>=8 && k<=8*Math.ceil(25/n)))
    assert.deepEqual(result.sizes,result.forecast.sizes)
    assert.ok(result.forecast.expected <= result.forecast.equal)
    assert.deepEqual(allocation(nodes.map(()=>measured(1))),even(n))
    if(n===10) assert.equal(result.forecast.candidates,92378)
    if(n===20) {
      assert.equal(result.forecast.candidates,1)
      assert.deepEqual(result.sizes,Array(20).fill(8))
    }
  }
  for(const size of [0,21]) assert.throws(()=>simulate(Array(size).fill({})),{status:400})
})

test("20,000 synthetic scheduling calls without a wall-clock assertion", t => {
  const teams = Array.from({length:20}, (_,n) =>
    Array.from({length:n+1}, (_,i)=>measured(1+i, .75+i, .8+i, 1.25+i, 1+i)))
  let assigned = 0
  const start = performance.now()
  for(let i=0; i<20000; i++) {
    const sizes = allocation(teams[i%teams.length])
    assigned += sizes.reduce((a,b)=>a+b)
  }
  const ms = performance.now()-start
  assert.equal(assigned,3200000)
  t.diagnostic("20,000 scheduler calls, 1–20 nodes, five observations each: "+ms.toFixed(1)+" ms")
})
