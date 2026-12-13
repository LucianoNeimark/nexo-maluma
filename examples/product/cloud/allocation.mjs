// One training round consumes all examples exactly once in whole MLX batches.
export const EXAMPLES = 160, BATCH = 8
const BLOCKS = EXAMPLES / BATCH
export const MAX_NODES = BLOCKS

const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length
export const median = xs => {
  const ordered=[...xs].sort((a,b)=>a-b)
  return (ordered[Math.floor((xs.length-1)/2)]+ordered[Math.floor(xs.length/2)])/2
}
// Two corroborating observations can replace an outdated regime. A single
// spike (especially a long poll or upload) should not move every shard.
function estimate(samples) {
  const last=samples.at(-1), previous=samples.at(-2)
  let window=samples
  if(samples.length===2 && last<previous*.7) {
    // The first job can include one-time initialization.
    window=[last]
  } else if(samples.length>=3) {
    const past=median(samples.slice(0,-2))
    const high=Math.max(last,previous), low=Math.min(last,previous)
    if((low>1.3*past || high<.7*past) && high<=1.5*low)
      window=samples.slice(-2)
  }
  const center=median(window)
  const mad=median(window.map(x=>Math.abs(x-center)))
  // Winsorize around the median before averaging. The floor accommodates
  // ordinary jitter when the median absolute deviation is close to zero.
  const radius=Math.max(.1*center, 3*mad)
  const value=mean(window.map(x=>Math.max(center-radius,Math.min(x,center+radius))))
  return {value,spread:mad}
}

function computeCost(rows,peers) {
  // Concurrent MLX processes can contend for a GPU. Prefer observations
  // with the current number of workers when they are available.
  const comparable=rows.filter(r=>r.peers===peers)
  const selected=comparable.length ? comparable : rows
  const units=selected.map(r=>r.compute/Math.ceil(r.count/BATCH))
  const compute=estimate(units)
  // A slowdown inside MLX scales with every block we give this node.
  // Hedge between its stable cost and the latest slower observation, and
  // plan for the full downside. A one-off upload stall doesn't scale this way.
  const excess=units.at(-1)-compute.value
  const hedge=excess>Math.max(.3*compute.value,3*compute.spread) ? excess/2 : 0
  return {unit:compute.value+hedge, spread:compute.spread+hedge}
}
export function profile(n,peers) {
  const rows=n?.observations || []
  if(!rows.length) return null
  // Model.batches caches exactly one ordered set of inputs. Reusing it
  // skips the frozen prefix. Evaluation also replaces that cache.
  const fresh=rows.filter(r=>!r.cached)
  const reused=rows.filter(r=>r.cached)
  const regular=rows.filter(r=>!r.extra)
  const delay=estimate((regular.length ? regular : rows).map(r=>Math.max(0,r.total-r.compute)))
  const cold=computeCost(fresh.length ? fresh : rows,peers)
  const warm=reused.length ? computeCost(reused,peers) : cold
  return {cold,warm,cache:n.cache,overhead:delay.value,jitter:delay.spread}
}

export function even(n) {
  if (!Number.isInteger(n) || n < 1 || n > MAX_NODES) {
    throw Object.assign(new RangeError("Expected 1 to 20 workers"), {status:400})
  }
  return Array.from({length:n}, (_,i) => BATCH*(Math.floor(BLOCKS/n) + Number(i < BLOCKS%n)))
}

// The existing forecast counts all positive compositions, including over-cap
// splits. Choose n-1 cuts among the 19 gaps without traversing those layouts.
function candidates(n) {
  let count = 1
  for (let k=1; k<n; k++) count = count * (BLOCKS-k) / k
  return count
}

function cost(p, offset, blocks, withRisk, deadline=Infinity) {
  const count = blocks*BATCH
  const hit = p.cache?.start === offset*BATCH && p.cache.count === count
  const rate = hit ? p.warm : p.cold
  const expected = p.overhead + rate.unit*count/BATCH
  if (expected >= deadline) return Infinity
  return withRisk ? expected + (p.jitter + rate.spread*count/BATCH) : expected
}

function improve(profiles, equal, baseline, equalRisk) {
  const n = profiles.length
  const cap = Math.ceil(1.25*BLOCKS/n)
  // dp[i][j]: least achievable worst risk for workers i..n-1 after j
  // batches. Each expected time must strictly beat the equal-split deadline.
  // Cache hits depend on both start and length, so costs need not be monotone.
  const dp = Array.from({length:n+1}, () => Array(BLOCKS+1).fill(Infinity))
  dp[n][BLOCKS] = 0
  for (let i=n-1; i>=0; i--) {
    const left = n-i
    const first = Math.max(i, BLOCKS-left*cap)
    const last = Math.min(i*cap, BLOCKS-left)
    for (let j=first; j<=last; j++) {
      const min = Math.max(1, BLOCKS-j-(left-1)*cap)
      const max = Math.min(cap, BLOCKS-j-(left-1))
      for (let k=min; k<=max; k++) {
        const tail = dp[i+1][j+k]
        if (tail >= dp[i][j]) continue
        const risk = cost(profiles[i], j, k, true, baseline)
        dp[i][j] = Math.min(dp[i][j], Math.max(risk, tail))
      }
    }
  }
  const limit = dp[0][0]
  if (limit >= equalRisk) return equal

  // Preserve the first optimum in ascending split order. A prior worker
  // can already set the global bottleneck, leaving slack for later ones.
  const sizes = []
  let offset = 0
  for (let i=0; i<n; i++) {
    for (let k=1; k<=cap && offset+k<=BLOCKS; k++) {
      if (dp[i+1][offset+k] <= limit && cost(profiles[i], offset, k, true, baseline) <= limit) {
        sizes.push(k*BATCH)
        offset += k
        break
      }
    }
  }
  return sizes
}

export function simulate(nodes) {
  const equal = even(nodes?.length)
  const profiles = nodes.map(n => profile(n,nodes.length))
  if (profiles.some(p => !p)) return {sizes:equal, forecast:null}

  function time(sizes, withRisk=false) {
    let offset=0, longest=0
    for (let i=0; i<profiles.length; i++) {
      const blocks = sizes[i]/BATCH
      longest = Math.max(longest, cost(profiles[i], offset, blocks, withRisk))
      offset += blocks
    }
    return longest
  }
  const baseline = time(equal)
  let sizes = improve(profiles, equal, baseline, time(equal,true))
  // Apply the 5% guard after selecting the lexicographically first risk optimum.
  if (time(sizes) > .95*baseline) sizes = equal
  return {sizes, forecast:{expected:time(sizes), equal:baseline,
    candidates:candidates(nodes.length), actual:null, sizes, interrupted:false}}
}

export function allocation(nodes) { return simulate(nodes).sizes }
