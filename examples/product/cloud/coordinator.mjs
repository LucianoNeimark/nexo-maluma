// One private team per deployment. An owner command, worker poll or result
// wakes the same agent. No correctness depends on a warm JS process.
import { createHmac, randomBytes, timingSafeEqual } from "node:crypto"

export const REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
const SIZE = 65536 * 4
const LEASE = 120_000, ONLINE = 30_000, INVITATION = 60 * 60_000
// A client that explicitly negotiated heartbeats gets four intervals of
// grace. It can't renew past the original deadline, even after reconnecting.
const PULSE_SECONDS = 4, GRACE_MS = PULSE_SECONDS * 4_000
const MAX_NODES = 4, EXAMPLES = 160, VALIDATION = 40
const token = () => randomBytes(16).toString("hex")
const matches = (a,b) => a.length === b.length && timingSafeEqual(a,b)
const integer = (x,lo,hi) => Number.isInteger(x) && x >= lo && x <= hi
const active = s => ["training","evaluating"].includes(s.status)

export class ProtocolError extends Error {
  constructor(status) { super("Invalid request or transition"); this.status = status }
}
function requireThat(condition, status=400) {
  if (!condition) throw new ProtocolError(status)
}

// Fixed, verified corpus order. Interleave the four labels so every block of
// four contains one of each. Workers validate the full corpus digest locally.
const labels = Array.from("depcdcpcdccddpdedppepepeppccpccccepdddceccdepccpdedcepdppeecepeddepeedcededepeepedcdpdccecpceeppdpddpcdccepdpceeedpeppddpceccccdpcccdcppdedcepededpeedpdepdcdpce")
const categories = [..."edpc"].map(label=>Array.from(labels.keys()).filter(i=>labels[i]===label))
const indices = Array.from({length:40},(_,i)=>categories.map(group=>group[i])).flat()

function initial() {
  return {
    version:1, seq:0, nodes:[], decisions:[], history:[], forecasts:[], tasks:[], current:null, best:null,
    run:null, status:"idle", reason:null, round:0, rounds:0, target:0,
    invite:null, inviteUntil:0,
  }
}
function record(s,at,action,why) {
  s.decisions.push({at,action,why})
  s.decisions = s.decisions.slice(-12)
}
const busy = (s,n) => s.tasks.some(t=>t.worker===n.id && t.lease)
const online = (s,n,now) => s.inviteUntil>now && !n.left && (now-n.seen<ONLINE || busy(s,n))
function release(s,now,worker) {
  for (const t of s.tasks) {
    if(t.lease && (t.worker===worker || t.until<=now || s.inviteUntil<=now)) {
      interrupted(s)
      const missed = t.until<=now
      const lost=s.nodes.find(n=>n.id===t.worker)
      if (lost) lost.cache=null
      if (lost && missed) lost.left=true
      t.lostAt=missed ? (t.lastPulse ?? t.sent) : now
      const why=missed ? "Se venció la reserva de "+(lost?.name ?? "un nodo")+"." : "El nodo salió del grupo."
      record(s,now,"Trabajo devuelto a la cola", why+" Conservo los demás aportes.")
      t.worker = t.lease = t.preferred = null
    }
    if (worker && t.preferred===worker) { t.preferred=null; t.returned=true }
  }
}

function summary(s,now) {
  const nodes = s.nodes.map(n=>({
    name:n.name, busy:busy(s,n), online:online(s,n,now), samples:n.samples,
    rate:n.speed ? Math.round(n.speed*10)/10 : null,
  }))
  return {
    status:s.status, run:s.run, round:s.round, rounds:s.rounds, history:s.history,
    target:s.target, reason:s.reason, decisions:s.decisions, forecasts:s.forecasts || [], nodes,
    queued:active(s) && !nodes.some(n=>n.online), parts:s.tasks.length,
    done:s.tasks.filter(t=>t.update).length, inviteUntil:s.inviteUntil>now ? s.inviteUntil : 0,
    available:!!s.best && !active(s), bestRound:s.best?.round ?? null,
  }
}

// Empirical transition model. A forecast spans planning through acceptance
// of all shards. Separate dispatch, compute and return so that only compute
// scales with microbatches. Never use the result of the round being predicted.
const BATCH=8
const BLOCKS=EXAMPLES/BATCH
const maxTime = values => Math.max(...values)
const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length
const median = xs => {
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
function profile(n,peers) {
  const rows=n.observations || []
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
function even(n) {
  return Array.from({length:n}, (_,i)=>BATCH*(Math.floor(BLOCKS/n)+Number(i<BLOCKS%n)))
}

export function simulate(nodes) {
  requireThat(nodes.length>=1 && nodes.length<=MAX_NODES)
  const profiles=nodes.map(n=>profile(n,nodes.length))
  const equal=even(nodes.length)
  // Probe all unknown participants with a balanced round first.
  if(profiles.some(p=>!p)) return {sizes:equal, forecast:null}
  function time(sizes,withRisk=false) {
    let start=0, longest=0
    for(const [i,p] of profiles.entries()) {
      const count=sizes[i]
      const cost=p.cache?.start===start && p.cache.count===count ? p.warm : p.cold
      const expected=p.overhead+cost.unit*count/BATCH
      const margin=withRisk ? p.jitter+cost.spread*count/BATCH : 0
      longest=Math.max(longest,expected+margin)
      start+=count
    }
    return longest
  }
  const risk = sizes => time(sizes,true)
  const baseline=time(equal)
  let sizes=equal, score=risk(equal), candidates=0
  // Evaluate every split with at least one complete microbatch per Mac.
  // Limit concentration: a device may throttle or go away after we commit.
  const cap=Math.ceil(1.25*BLOCKS/nodes.length)
  function consider(prefix,left) {
    if(prefix.length<nodes.length-1) {
      const remaining=nodes.length-1-prefix.length
      for(let k=1;k<=left-remaining;k++) consider([...prefix,k*BATCH],left-k)
      return
    }
    const split=[...prefix,left*BATCH]
    candidates++
    const cost=risk(split)
    if(maxTime(split)>cap*BATCH || cost>=score || time(split)>=baseline) return
    sizes=split
    score=cost
  }
  consider([],BLOCKS)
  // Avoid churn for a predicted gain smaller than typical timing noise.
  if (time(sizes)>.95*baseline) sizes=equal
  return {sizes,forecast:{expected:time(sizes), equal:baseline, candidates,
    actual:null, sizes, interrupted:false}}
}

export function allocation(nodes) { return simulate(nodes).sizes }

function interrupted(s) {
  const last=s.forecasts?.at(-1)
  if(last && last.round===s.round && last.actual===null) last.interrupted=true
}

function planRound(s,now) {
  const nodes = s.nodes.filter(n=>online(s,n,now))
  requireThat(nodes.length,409)
  const {sizes,forecast}=simulate(nodes)
  s.status="training"
  s.round++
  s.plannedAt=now
  // Only compare quality to runs with exactly the same sequence of index
  // splits and preceding score. Anonymous worker names do not enter the key.
  s.splits ??= []
  s.splits.push(sizes.join(","))
  const key=s.splits.join("/")+":"+s.history.at(-1).correct
  const evidence=(s.memory || []).filter(row=>row.key===key).slice(-8)
  if (evidence.length>=2) {
    record(s,now,"Estimé la próxima evaluación","Encontré "+evidence.length+" rondas comparables.")
    s.history.at(-1).next={expected:Math.round(median(evidence.map(row=>row.correct))),seen:evidence.length}
  }
  s.memoryKey=key
  s.forecasts ??= []
  if (forecast) s.forecasts.push({...forecast,round:s.round,slots:nodes.map(n=>n.slot)})
  for(const n of s.nodes) n.samples=0
  let start=0
  s.tasks=nodes.map((n,i)=>{
    const part = indices.slice(start,start+sizes[i])
    start+=sizes[i]
    return {indices:part, start:start-sizes[i], preferred:n.id, reserveUntil:now+8_000}
  })
  const split = nodes.map((n,i)=>n.name+" · "+sizes[i]).join(" / ")
  const why = nodes.length===1 ? "Hay un solo nodo disponible." :
    !forecast ? "Estoy midiendo la velocidad de los nodos con un reparto parejo." :
    forecast.expected===forecast.equal ? "Un reparto parejo es la opción más estable según las últimas mediciones." :
    "Comparé "+forecast.candidates+" repartos y limité la carga del nodo más rápido por si baja su rendimiento."
  record(s,now,"Ronda "+s.round+" · "+split,why)
}
function evaluate(s,now,{correct,loss}) {
  requireThat(integer(correct,0,VALIDATION))
  const score={round:s.round, correct, total:VALIDATION, loss, ...s.roundStats}
  const previous=s.history.at(-1)
  if (s.round && s.memoryKey) {
    if(previous?.next) score.forecast=previous.next
    s.memory=[...(s.memory || []),{key:s.memoryKey,correct}].slice(-96)
    s.memoryKey=null
  }
  s.history.push(score)
  if(s.round && (!s.best || correct>s.best.correct || (correct===s.best.correct && loss<s.best.loss))) {
    s.best={...score, adapter:s.current}
  }
  const goal=s.target>0 && correct>=s.target
  if(goal || s.round>=s.rounds) {
    s.reason=goal ? "goal" : "limit"
    s.status="completed"
    s.tasks=[]
    s.current=null
    const result = s.best ? "Guardé el ajuste de la ronda "+s.best.round+" con "+s.best.correct+" de 40 aciertos." :
      "El modelo base ya cumple la meta. No hizo falta ajustarlo."
    record(s,now,goal ? "Objetivo alcanzado" : "Llegué al límite de rondas",result)
  } else {
    record(s,now,"Evalué "+correct+" de 40 aciertos",s.target ?
      "Sigo entrenando para llegar a "+s.target+"." : "Todavía quedan rondas.")
    planRound(s,now)
  }
}
function validateAdapter(value) {
  requireThat(typeof value==="string" && value.length===4*Math.ceil(SIZE/3))
  const bytes=Buffer.from(value,"base64")
  requireThat(bytes.length===SIZE && bytes.toString("base64")===value)
  for(let i=0;i<SIZE;i+=4) requireThat(Number.isFinite(bytes.readFloatLE(i)))
}
function aggregate(tasks) {
  const sources=tasks.map(t=>Buffer.from(t.update,"base64"))
  const out=Buffer.alloc(SIZE)
  for(let i=0;i<SIZE;i+=4) {
    let sum=0
    for(let j=0;j<tasks.length;j++) sum+=sources[j].readFloatLE(i)*tasks[j].indices.length
    out.writeFloatLE(sum/EXAMPLES,i)
  }
  return out.toString("base64")
}
function leasedTask(s,now,b) {
  const t=s.tasks.find(task=>task.lease && task.lease===b.lease && task.worker===b.id)
  requireThat(t && t.until>now,409)
  return t
}
function pulse(s,now,b) {
  const t=leasedTask(s,now,b)
  requireThat(t.pulse,409)
  if(now>t.lastPulse) {
    t.lastPulse=now
    t.until=Math.min(t.sent+LEASE,now+GRACE_MS)
    s.nodes.find(n=>n.id===b.id).seen=now
  }
  return {accepted:true}
}

function accept(s,now,b) {
  const t=leasedTask(s,now,b)
  requireThat(Number.isFinite(b.seconds) && b.seconds>0 && b.seconds<=120 &&
    Number.isFinite(b.loss) && b.loss>=0 && b.loss<1e6)
  const n=s.nodes.find(n=>n.id===b.id)
  n.seen=now
  t.lease=null
  if (s.status==="evaluating") {
    requireThat(!Object.hasOwn(b,"adapter"))
    n.cache=null
    evaluate(s,now,b)
  } else {
    requireThat(!Object.hasOwn(b,"correct"))
    validateAdapter(b.adapter)
    t.update=b.adapter
    const compute=Math.max(.01,b.seconds)
    const from=t.reassigned ? t.sent : (s.plannedAt ?? t.sent)
    const count=t.indices.length
    const start=t.start ?? indices.indexOf(t.indices[0])
    const cached=n.cache?.start===start && n.cache.count===count
    n.cache={start,count}
    // A replacement batch informs compute time under the reduced group,
    // but waiting for its former lease to expire is not a network sample.
    const row={count,compute,total:Math.max(compute,(now-from)/1000),
      cached,peers:t.peers??s.tasks.length,extra:n.samples>0}
    n.observations=[...(n.observations || []),row].slice(-5)
    // Keep the replay in commit order even when several replacements
    // complete in a different order than their original ranges.
    t.measurement={slot:n.slot,order:s.tasks.filter(p=>p.update).length,...row}
    n.speed=count/compute
    n.samples+=t.indices.length
    if(s.tasks.every(task=>task.update)) {
      const prediction=s.forecasts?.at(-1)
      if(prediction?.round===s.round) prediction.actual=Math.max(0,(now-s.plannedAt)/1000)
      // The original indices survive every attempt. Commit one contribution
      // per part and retain a small receipt after discarding the raw updates.
      const used=s.tasks.flatMap(part=>part.indices)
      requireThat(used.length===EXAMPLES && new Set(used).size===EXAMPLES &&
        used.every(index=>integer(index,0,EXAMPLES-1)),503)
      const attempts=s.tasks.reduce((total,part)=>total+(part.attempts??1),0)
      s.roundStats={
        samples:used.length,parts:s.tasks.length,attempts,reassigned:attempts-s.tasks.length,
        recoverySeconds:Math.max(...s.tasks.map(p=>p.recoverySeconds??0)),
        trainSeconds:s.plannedAt==null ? null : Math.max(0,(now-s.plannedAt)/1000),
        measurements:s.tasks.flatMap(p=>p.measurement ? [p.measurement] : [])
          .sort((a,b)=>a.order-b.order),
        sizes:s.tasks.map(p=>p.indices.length)
      }
      s.current=aggregate(s.tasks)
      s.tasks=[{}]
      s.status="evaluating"
      record(s,now,"Combiné los ajustes","Ponderé cada aporte por su cantidad de ejemplos. Ahora compruebo el resultado con 40 consultas aparte.")
    }
  }
  return {accepted:true}
}

function offer(s,now,id,heartbeats) {
  let node=s.nodes.find(n=>n.id===id)
  if(!node) {
    if(s.nodes.length>=MAX_NODES) {
      const free=s.nodes.findIndex(n=>!online(s,n,now))
      requireThat(free>=0,409)
      release(s,now,s.nodes[free].id)
      s.nodes.splice(free,1)
    }
    node={id,slot:++s.seq,name:"Nodo "+String(s.seq).padStart(2,"0"),samples:0}
    s.nodes.push(node)
  }
  if(!node.seen || node.left || now-node.seen>=12_000) node.seen=now
  node.left=false
  if(active(s)) node.participating=s.run
  let t=s.tasks.find(t=>t.lease && t.worker===id)
  if(!t) {
    const available=s.tasks.filter(t=>!t.lease && !t.update)
    t=available.find(t=>t.preferred===id) || available.find(t=>!t.preferred || now>=t.reserveUntil)
    if (t) {
      const retry=t.sent!=null || (t.preferred && t.preferred!==id) || t.returned
      if(retry) { interrupted(s); t.reassigned=true }
      if (t.lostAt!=null) {
        t.recoverySeconds=Math.max(t.recoverySeconds??0,(now-t.lostAt)/1000)
        delete t.lostAt
      }
      const attempts=(t.attempts??(t.sent!=null ? 1 : 0))+1
      const peers=s.nodes.filter(n=>online(s,n,now)).length
      Object.assign(t,{lease:token(),worker:id,sent:now,attempts,pulse:heartbeats,peers,
        lastPulse:now,until:now+(heartbeats ? GRACE_MS : LEASE)})
      if(retry) record(s,now,"Reasigné trabajo a "+node.name,"El lote seguía pendiente. No hace falta repetir los demás.")
      else if(s.status==="evaluating") record(s,now,"Pedí una evaluación a "+node.name,
        s.round ? "Voy a comparar la nueva versión con la anterior." : "Primero necesito medir el modelo base.")
    }
  }
  // A new Mac joining after an earlier run can wait for the next goal.
  const status = !active(s) && node.participating!==s.run ? "idle" : s.status
  return {status,run:s.run,wait:active(s)?1.5:7,job:t ? {
    lease:t.lease,kind:s.status==="training"?"train":"evaluate",round:s.round,
    ...(t.indices ? {indices:t.indices} : {}),...(t.pulse ? {pulse:PULSE_SECONDS} : {}),adapter:s.current,
  }:null}
}

const workerActions=new Set(["poll","result","leave","heartbeat"])
const ownerActions=new Set(["state","start","stop","invite","revoke","download"])
export class Coordinator {
  constructor(store,secret,clock=Date.now) {
    requireThat(Buffer.isBuffer(secret) && secret.length===32,503)
    this.store=store
    this.secret=secret
    this.clock=clock
  }
  sign(data) { return createHmac("sha256",this.secret).update(data).digest() }
  ownerKey() { return "nxo_"+this.sign("nexo-owner-v1").toString("base64url") }
  // Discard invalid signatures before any storage access. A valid worker still
  // needs to match the live invitation and its server-side expiration.
  authorize(key,op) {
    requireThat(typeof key==="string" && /^nx[ow]_[\w-]{43}$/.test(key),401)
    if(key.startsWith("nxo_")) {
      requireThat(matches(Buffer.from(key),Buffer.from(this.ownerKey())),401)
      requireThat(ownerActions.has(op),403)
    } else {
      const raw=Buffer.from(key.slice(4),"base64url")
      requireThat(matches(raw.subarray(16),this.sign(raw.subarray(0,16)).subarray(0,16)),401)
      requireThat(workerActions.has(op),403)
    }
  }
  act(s,key,b,now) {
    if(workerActions.has(b.op)) {
      requireThat(s.inviteUntil>now && s.invite===this.sign(key).toString("hex"),403)
      requireThat(typeof b.id==="string" && /^[0-9a-f]{32}$/.test(b.id))
    }
    // Recheck on every CAS retry, including cleanup by an integration test.
    if(ownerActions.has(b.op)) {
      if(Object.hasOwn(b,"ifRun")) requireThat(b.ifRun===s.run,409)
      if(Object.hasOwn(b,"ifInviteUntil"))
        requireThat(b.ifInviteUntil===(s.inviteUntil>now ? s.inviteUntil : 0),409)
    }
    // Existing v1 nodes already have an anonymous, monotonically numbered name.
    for(const n of s.nodes) n.slot ??= Number(n.name.slice(5))
    release(s,now)
    switch(b.op) {
      case "invite":
      case "revoke": {
        for(const n of s.nodes) { release(s,now,n.id); n.left=true }
        // Guarded cleanup identifies an invitation by expiry. Preserve the
        // high-water mark across revocations and concurrent clock ticks.
        s.lastInviteUntil=Math.max(s.lastInviteUntil??0,s.inviteUntil)
        s.invite=null
        s.inviteUntil=0
        if(b.op==="revoke") break
        const nonce=randomBytes(16)
        const code="nxw_"+Buffer.concat([nonce,this.sign(nonce).subarray(0,16)]).toString("base64url")
        s.invite=this.sign(code).toString("hex")
        s.inviteUntil=Math.max(now+INVITATION,s.lastInviteUntil+1)
        return {code,expires:s.inviteUntil}
      }
      case "start":
        requireThat(!active(s),409)
        requireThat(integer(b.rounds,1,8) && integer(b.target ?? 0,0,40))
        Object.assign(s,{run:token(),status:"evaluating",round:0,rounds:b.rounds,target:b.target??0,
          history:[],tasks:[{}],current:null,best:null,reason:null,decisions:[],forecasts:[],splits:[],memoryKey:null,roundStats:null})
        s.nodes=s.nodes.filter(n=>online(s,n,now))
        for(const n of s.nodes) { n.samples=0; n.participating=s.run }
        if(s.nodes.some(n=>online(s,n,now))) record(s,now,"Preparé la evaluación inicial","Voy a medir los aciertos antes de ajustar el modelo.")
        else record(s,now,"Guardé el objetivo","Espero una Mac disponible para evaluar el modelo base. Podés cerrar el panel.")
        break
      case "stop":
        requireThat(active(s),409)
        interrupted(s)
        Object.assign(s,{status:"stopped",tasks:[],current:null,reason:"stopped"})
        record(s,now,"Detuve el entrenamiento","Se cancelaron los lotes pendientes por pedido del equipo.")
        break
      case "poll":
        requireThat(b.revision===REVISION,422)
        return offer(s,now,b.id,b.heartbeat===true)
      case "heartbeat": return pulse(s,now,b)
      case "leave": {
        const node=s.nodes.find(n=>n.id===b.id)
        if(node) { node.left=true; release(s,now,node.id) }
        return {accepted:true}
      }
      case "result": return accept(s,now,b)
      case "download":
        requireThat(s.best && !active(s),409)
        return Buffer.from(s.best.adapter,"base64")
    }
    return summary(s,now)
  }
  async request(key,b) {
    requireThat(b && typeof b==="object" && !Array.isArray(b))
    this.authorize(key,b.op)
    for(let attempt=0;attempt<8;attempt++) {
      const {value,etag}=await this.store.load()
      const s=value??initial()
      requireThat(s.version===1,503)
      const before=JSON.stringify(s)
      const response=this.act(s,key,b,this.clock())
      if(before===JSON.stringify(s) || await this.store.save(s,etag)) return response
      // Another worker advanced the team. Re-read, never write a stale plan.
    }
    throw new ProtocolError(503)
  }
}
