// node tests/product/cloud-benchmark.mjs
// Offline, paired, synthetic experiment. It does not run or time an ML model.
import assert from 'node:assert/strict'
import { allocation } from '../../examples/product/cloud/coordinator.mjs'

// Fixed second stream for the post-change check. The planner never sees the seed.
const SEED = process.argv.includes("--holdout") ? 0x6d617274 : 0x4e45584f
const EXAMPLES = 160
const BATCH = 8
const TRIALS = 600 // 200 per group size, fixed before evaluating the policy.
const scenarios = ['homogeneous', 'heterogeneous', 'unexpectedShift']

function randomStream(seed) {
  let x = seed >>> 0
  return () => {
    x ^= x << 13
    x ^= x >>> 17
    x ^= x << 5
    return (x >>> 0) / 2 ** 32
  }
}

// Treat the last, partially filled microbatch as a full GPU step. Uniform
// gets the strongest evenly balanced baseline: it wastes no partial steps.
const work = count => BATCH * Math.ceil(count / BATCH)
const compute = (count, node) => work(count) / node.speed
const finish = (sizes, nodes) => Math.max(...sizes.map((count, i) =>
  count === 0 ? 0 : nodes[i].delay + compute(count, nodes[i])))

function uniform(n) {
  const batches = EXAMPLES / BATCH
  return Array.from({length: n}, (_, i) =>
    BATCH * (Math.floor(batches / n) + Number(i < batches % n)))
}

// The same relative measurement noise applies to each synthetic device.
// It is independent across observations and between transport and compute.
function jitter(node, random) {
  return {speed: node.speed * (.9 + .2 * random()), delay: node.delay * (.9 + .2 * random())}
}

function observe(device, random) {
  const observations = [16, 32, 56, 80].map(count => {
    const past = jitter(device, random)
    const seconds = compute(count, past)
    return {count, compute: seconds, total: seconds + past.delay}
  })
  // The two legacy fields use the same EWMA as the cloud coordinator.
  const blend = (previous, value) => previous == null ? value : .6 * previous + .4 * value
  let speed, delay
  for (const row of observations) {
    speed = blend(speed, row.count / row.compute)
    delay = blend(delay, row.total - row.compute)
  }
  return {speed, delay, observations}
}

function trial(scenario, index) {
  const n = 2 + index % 3
  const random = randomStream((SEED + Math.imul(index + 1, 0x9e3779b9)) >>> 0)
  const same = scenario === 'homogeneous'
  const devices = Array.from({length: n}, () => same
    ? {speed: 40, delay: .2}
    : {speed: 12 * 8 ** random(), delay: .05 + .75 * random()})
  const prior = devices.map(device => observe(device, random))
  const baseline = uniform(n)
  const sizes = allocation(structuredClone(prior))
  for (const split of [sizes, baseline]) {
    assert.equal(split.length, n)
    assert.ok(split.every(count => Number.isInteger(count) && count >= 0))
    assert.equal(split.reduce((a, b) => a + b, 0), EXAMPLES)
  }
  // Forecast from the available history only. This common estimator need
  // not be the internal objective of allocation(). Neither policy sees truth.
  const forecast = {uniform: finish(baseline, prior), policy: finish(sizes, prior)}
  const truth = same ? Array(n).fill(jitter(devices[0], random))
    : devices.map(device => jitter(device, random))
  if (scenario === 'unexpectedShift') {
    // Stress test, not a frequency estimate. Use the exact same histories and
    // fresh noise as heterogeneous, then swap the formerly fastest and slowest.
    const order = devices.map((_, i) => i).sort((a, b) => devices[a].speed - devices[b].speed)
    const slow = order[0], fast = order.at(-1)
    ;[truth[slow], truth[fast]] = [truth[fast], truth[slow]]
  }
  const reference = finish(baseline, truth)
  const actual = finish(sizes, truth)
  return {index, baseline, sizes, forecast, reference, actual, slowdown: 100 * (actual / reference - 1)}
}

const round = x => Math.round(x * 1000) / 1000
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length
const p95 = xs => [...xs].sort((a, b) => a - b)[Math.ceil(.95 * xs.length) - 1]
const stats = xs => ({mean: round(mean(xs)), p95: round(p95(xs))})

function benchmark(name) {
  const runs = Array.from({length: TRIALS}, (_, i) => trial(name, i))
  const reference = runs.map(r => r.reference), actual = runs.map(r => r.actual)
  const better = runs.filter(r => r.slowdown < -1e-8).length
  const worse = runs.filter(r => r.slowdown > 1e-8).sort((a, b) => b.slowdown - a.slowdown)
  return {
    forecastSeconds: {
      uniform: stats(runs.map(r => r.forecast.uniform)),
      policy: stats(runs.map(r => r.forecast.policy)),
    },
    hiddenSeconds: {uniform: stats(reference), policy: stats(actual)},
    meanReductionPct: round(100 * (1 - mean(actual) / mean(reference))),
    p95ReductionPct: round(100 * (1 - p95(actual) / p95(reference))),
    better, equal: TRIALS - better - worse.length, worse: worse.length,
    worstRegressions: worse.slice(0, 3).map(r => ({
      trial: r.index, uniform: r.baseline, policy: r.sizes,
      uniformSeconds: round(r.reference), policySeconds: round(r.actual),
      slowdownPct: round(r.slowdown),
    })),
  }
}

console.log(JSON.stringify({
  synthetic: true, seed: SEED, trialsPerScenario: TRIALS, examples: EXAMPLES, microbatch: BATCH,
  metric: 'Maximum worker time per round. Positive reduction means faster than uniform.',
  shock: 'Swap fastest and slowest profiles after observing four prior jobs.',
  results: Object.fromEntries(scenarios.map(name => [name, benchmark(name)])),
}, null, 2))
