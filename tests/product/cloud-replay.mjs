// Replay the previous predictor on a real cloud_disconnect.py report.
// Only score rounds where both policies picked the exact allocation measured.
import assert from "node:assert/strict"
import {readFileSync} from "node:fs"
import {resolve} from "node:path"
import {pathToFileURL} from "node:url"

const [baseline,path]=process.argv.slice(2)
assert.ok(baseline && path,"Usage: node tests/product/cloud-replay.mjs previous.mjs report.json")
const {simulate}=await import(pathToFileURL(resolve(baseline)).href)
const report=JSON.parse(readFileSync(path,"utf8"))
assert.equal(report.validation,true)
assert.equal(report.status,"completed")
const histories=new Map(), scored=[], excluded=[]
for(const round of report.history) {
  if(!round.round) continue
  const forecast=report.forecasts.find(f=>f.round===round.round)
  if(forecast) {
    const nodes=forecast.slots.map(slot=>({observations:histories.get(slot)}))
    const prior=simulate(structuredClone(nodes))
    assert.equal(forecast.actual,round.trainSeconds)
    assert.deepEqual(forecast.sizes,round.sizes)
    if(forecast.interrupted || round.reassigned) {
      excluded.push({round:round.round,reason:"interrupted"})
    } else if(!prior.forecast || !prior.sizes.every((size,i)=>size===round.sizes[i])) {
      excluded.push({round:round.round,reason:"different allocation"})
    } else {
      scored.push({round:round.round,before:prior.forecast.expected,
        after:forecast.expected,actual:forecast.actual})
    }
  }
  // The old server appended all accepted parts, including replacements.
  assert.equal(round.measurements.length,round.parts)
  for(const {slot,count,total,compute} of round.measurements) {
    const history=histories.get(slot)??[]
    histories.set(slot,[...history,{count,total,compute}].slice(-5))
  }
}
assert.ok(scored.length)
const mae=key=>scored.reduce((s,r)=>s+Math.abs(r[key]-r.actual),0)/scored.length
console.log(JSON.stringify({scored,excluded,maeSeconds:{before:mae("before"),after:mae("after")}},null,2))
