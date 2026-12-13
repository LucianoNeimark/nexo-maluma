// node tests/product/cloud-sequence.mjs /absolute/previous.mjs /absolute/next.mjs [--holdout]
// Synthetic, paired one-round-ahead forecasts. No GPU, server, network or storage.
import assert from 'node:assert/strict'
import {isAbsolute} from 'node:path'
import {pathToFileURL} from 'node:url'

const SEED = process.argv.at(-1)==="--holdout" ? 0x710dcb56 : 0x51e0a7c3
const TRIALS = 120
const GROUPS = [2, 3, 4]
const EXAMPLES = 160, BATCH = 8, ROUNDS = 8
// Seconds per microbatch, fixed transport seconds, maximum polling jitter.
const scenarios = {
  stable:      {compute: [.08, .42], delay: [.05, .40], poll: .12},
  sustained:   {compute: [.11, .38], delay: [.10, .35], poll: .16},
  networkSpike:{compute: [.07, .33], delay: [.12, .48], poll: .20},
  coldStart:   {compute: [.10, .45], delay: [.06, .25], poll: .10},
}

function randomStream(seed) {
  // Mulberry32. Each trace has its own stream, unrelated to any policy.
  let x = seed >>> 0
  return (low, high) => {
    x = (x + 0x6d2b79f5) >>> 0
    let y = Math.imul(x ^ (x >>> 15), x | 1)
    y ^= y + Math.imul(y ^ (y >>> 7), y | 61)
    const unit = ((y ^ (y >>> 14)) >>> 0) / 2 ** 32
    return low + unit * (high - low)
  }
}

function* environment(name, n, trial) {
  const config = scenarios[name]
  const stream = (Object.keys(scenarios).indexOf(name) * GROUPS.length + n - 2) * TRIALS + trial
  const draw = randomStream(SEED + stream)
  const affected = Math.floor(draw(0, n))
  const devices = Array.from({length: n}, () => ({
    unit: draw(...config.compute), fixed: draw(...config.delay),
  }))
  for (let round = 1; round <= ROUNDS; round++) {
    yield devices.map((node, index) => {
      let unit = node.unit * draw(.92, 1.08)
      let overhead = node.fixed + draw(0, config.poll)
      let setup = 0
      if (name === 'sustained' && round >= 5 && index === affected) {
        // Equal numbers of compute-only, transport-only and mixed slowdowns.
        if (trial % 3 !== 1) unit *= 2.8
        if (trial % 3 !== 0) overhead += .65
      }
      if (name === 'networkSpike' && round === 5 && index === affected) {
        overhead += draw(1.8, 3.5)
      }
      if (name === 'coldStart' && round === 1) setup = draw(1.2, 4.2)
      return {unit, overhead, setup}
    })
  }
}

function even(n) {
  const batches = EXAMPLES / BATCH
  return Array.from({length: n}, (_, i) =>
    BATCH * (Math.floor(batches / n) + Number(i < batches % n)))
}

function decide(simulate, nodes, round) {
  // Never share the other policy's allocation or observer state.
  // Invoke the agent policy too. No evaluation outcomes are available in
  // this timing-only trace. Prior versions ignore the extra argument.
  const {sizes, forecast} = simulate(structuredClone(nodes), {
    memory:[],splits:[],passes:1,target:0,previous:0,
  })
  assert.equal(sizes.length, nodes.length)
  assert.ok(sizes.every(size => Number.isInteger(size) && size > 0))
  assert.equal(sizes.reduce((sum, count) => sum + count, 0), EXAMPLES)
  if (round > 1) assert.ok(Number.isFinite(forecast?.expected) && forecast.expected > 0,
    'Every round after the probe must have a duration forecast')
  return {sizes, expected: forecast?.expected}
}

function execute(sizes, truth, nodes) {
  // Both policies see the same potential costs for a given node and load.
  // A partial microbatch costs a full step. As in the coordinator, wall-clock
  // measurements use milliseconds and include time waiting for a poll.
  return Math.max(...sizes.map((count, i) => {
    const {unit, overhead, setup} = truth[i]
    const compute = Math.max(.01, setup + unit * Math.ceil(count / BATCH))
    const total = Math.max(compute, Math.round(1000 * (compute + overhead)) / 1000)
    if (nodes) {
      const history = nodes[i].observations
      history.push({count, compute, total})
      if (history.length > 5) history.shift()
    }
    return total
  }))
}

function sequence(name, n, trial, before, after) {
  const environmentSteps = environment(name, n, trial)
  const makeNodes = () => Array.from({length:n}, () => ({observations:[]}))
  const previous = makeNodes(), next = makeNodes()
  const rows = []
  for (let round = 1; round <= ROUNDS; round++) {
    const a = decide(before, previous, round)
    const b = decide(after, next, round)
    // Only draw the latent compute and network costs after both decisions.
    const {value: truth} = environmentSteps.next()
    const oldTime = execute(a.sizes, truth, previous)
    const newTime = execute(b.sizes, truth, next)
    if (round === 1) continue
    rows.push({round, n, oldTime, newTime, uniform:execute(even(n), truth),
      oldError:Math.abs(a.expected - oldTime), newError:Math.abs(b.expected - newTime)})
  }
  return rows
}

const mean = xs => xs.reduce((a,b) => a+b, 0) / xs.length
const p95 = xs => [...xs].sort((a,b) => a-b)[Math.ceil(.95 * xs.length)-1]
const fixed = value => Number(value.toFixed(5))
const stats = xs => ({mean:fixed(mean(xs)), p95:fixed(p95(xs))})

function compare(current, reference) {
  const reduction = fn => fn(reference) ? fixed(100 * (1 - fn(current) / fn(reference))) : null
  const faster = current.filter((v,i) => v < reference[i] - 1e-9).length
  const slower = current.filter((v,i) => v > reference[i] + 1e-9).length
  return {meanReductionPct:reduction(mean), p95ReductionPct:reduction(p95),
    better:faster, equal:current.length-faster-slower, worse:slower}
}

function summary(rows) {
  const column = key => rows.map(row => row[key])
  const uniform = column('uniform'), previous = column('oldTime'), next = column('newTime')
  const oldError = column('oldError'), newError = column('newError')
  return {
    rounds:rows.length,
    absoluteErrorSeconds:{previous:stats(oldError), next:stats(newError), change:compare(newError, oldError)},
    durationSeconds:{uniform:stats(uniform), previous:stats(previous), next:stats(next)},
    nextVsPrevious:compare(next, previous),
    nextVsUniform:compare(next, uniform),
    previousVsUniform:compare(previous, uniform),
  }
}

const paths = process.argv.slice(2)
if(paths.at(-1)==="--holdout") paths.pop()
assert.ok(paths.length === 2 && paths.every(isAbsolute),
  'Usage: node tests/product/cloud-sequence.mjs /absolute/previous.mjs /absolute/next.mjs [--holdout]')
const [before, after] = await Promise.all(paths.map(async path => {
  const {simulate} = await import(pathToFileURL(path).href)
  assert.equal(typeof simulate, 'function', 'Both files must export simulate(nodes)')
  return simulate
}))
const all = [], results = {}
for (const name of Object.keys(scenarios)) {
  const rows = []
  for (const n of GROUPS) {
    for (let trial = 0; trial < TRIALS; trial++) rows.push(...sequence(name, n, trial, before, after))
  }
  all.push(...rows)
  const byNodes = Object.fromEntries(GROUPS.map(n => [n,summary(rows.filter(row => row.n === n))]))
  const byRound = {}
  for (let round = 2; round <= ROUNDS; round++) {
    const subset = rows.filter(r => r.round === round)
    byRound[round] = {
      previousMAE:fixed(mean(subset.map(r => r.oldError))),
      nextMAE:fixed(mean(subset.map(r => r.newError))),
      previousSeconds:fixed(mean(subset.map(r => r.oldTime))),
      nextSeconds:fixed(mean(subset.map(r => r.newTime))),
      uniformSeconds:fixed(mean(subset.map(r => r.uniform))),
    }
  }
  results[name] = {...summary(rows), byNodes, byRound}
}
assert.equal(all.length, TRIALS * GROUPS.length * Object.keys(scenarios).length * (ROUNDS - 1))
console.log(JSON.stringify({
  synthetic:true, seed:SEED, trialsPerGroup:TRIALS, groups:GROUPS, scoredRounds:[2,ROUNDS],
  metric:'Maximum worker time per round in seconds. Positive reductions favor the next policy.',
  error:'Absolute error of forecast.expected versus the chosen allocation. Mean is MAE. P95 is nearest rank.',
  timing:'Matched hidden costs, separate rolling histories. Sustained and transient shocks first occur in round 5.',
  overall:summary(all), results,
}, null, 2))
