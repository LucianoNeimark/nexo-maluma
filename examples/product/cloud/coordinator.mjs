// One private team per deployment. An owner command, worker poll or result
// wakes the same agent. No correctness depends on a warm JS process.
import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto"

import {BATCH, EXAMPLES, MAX_NODES, median, simulate} from "./allocation.mjs"
export {simulate, allocation} from "./allocation.mjs"

export const REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
const SIZE = 65536 * 4
const LEASE = 120_000, ONLINE = 30_000, INVITATION = 60 * 60_000
// A client that explicitly negotiated heartbeats gets four intervals of
// grace. It can't renew past the original deadline, even after reconnecting.
const PULSE_SECONDS = 4, GRACE_MS = PULSE_SECONDS * 4_000
const VALIDATION = 40
// Both clients hash the canonical, ordered rows. Only these fingerprints and
// the row indices cross the wire. This is a compatibility check, not attestation.
export const CORPUS = Object.freeze({
  train:"511f62fbb9a815375f89adba660a893f09cbc7d18ef4cac5db3a3f858acd87d5",
  eval:"bec95ae2820dc64b6a3d0e699333f5c906b4f60b473a52743d8f9f09af5631a6",
})
const RECIPE = [REVISION,CORPUS.train,CORPUS.eval,"mlx-lora-v1"].join("/")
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
const assigned = (t,id) => t.worker===id && t.lease ? t : t.backup?.worker===id ? t.backup : null
const busy = (s,n) => s.tasks.some(t=>assigned(t,n.id))
const online = (s,n,now) => s.inviteUntil>now && !n.left && (now-n.seen<ONLINE || busy(s,n))
function release(s,now,worker) {
  const expired=job=>job?.lease && (job.worker===worker || job.until<=now || s.inviteUntil<=now)
  function forget(job) {
    const node=s.nodes.find(n=>n.id===job.worker)
    if(node) {
      node.cache=null
      if(job.until<=now) node.left=true
    }
    return node
  }
  for (const t of s.tasks) {
    if(expired(t.backup)) {
      forget(t.backup)
      t.failedBackup=true
      delete t.backup
    }
    if(expired(t)) {
      interrupted(s)
      const missed=t.until<=now
      const lost=forget(t)
      if(t.backup) {
        // Keep the already running replacement, including its own clock.
        Object.assign(t,t.backup)
        delete t.backup
        record(s,now,"El relevo sigue en curso","El nodo original salió. Conservo los demás aportes.")
      } else {
        t.lostAt=missed ? (t.lastPulse ?? t.sent) : now
        const why=missed ? "Se venció la reserva de "+(lost?.name ?? "un nodo")+"." : "El nodo salió del grupo."
        record(s,now,"Trabajo devuelto a la cola", why+" Conservo los demás aportes.")
        t.worker = t.lease = t.preferred = null
      }
    }
    if (worker && t.preferred===worker) { t.preferred=null; t.returned=true }
  }
}

function summary(s,now) {
  const nodes = s.nodes.map(n=>({
    name:n.name, busy:busy(s,n), online:online(s,n,now), samples:n.samples,
    rate:n.speed ? Math.round(n.speed*10)/10 : null,
  }))
  const completed = s.tasks.reduce((sum,t)=>sum+(t.update ? t.indices.length : 0),0)
  return {
    capacity:MAX_NODES, totalExamples:EXAMPLES, released:s.released ?? 0,
    optimize:!!s.optimize, passes:s.passes ?? 1, mixed:!!s.mixed,
    verifiedNodes:s.nodes.filter(n=>online(s,n,now) && n.verified).length,
    completedExamples:s.status==="training" ? completed :
      s.round && ["evaluating","completed"].includes(s.status) ? EXAMPLES : 0,
    status:s.status, run:s.run, round:s.round, rounds:s.rounds, history:s.history,
    target:s.target, reason:s.reason, decisions:s.decisions, forecasts:s.forecasts || [], nodes,
    queued:active(s) && !nodes.some(n=>n.online), parts:s.tasks.length,
    done:s.tasks.filter(t=>t.update).length, inviteUntil:s.inviteUntil>now ? s.inviteUntil : 0,
    available:!!s.best && !active(s), bestRound:s.best?.round ?? null,
  }
}

function interrupted(s) {
  const last=s.forecasts?.at(-1)
  if(last && last.round===s.round && last.actual===null) last.interrupted=true
}

function planRound(s,now) {
  const nodes = s.nodes.filter(n=>online(s,n,now))
  requireThat(nodes.length,409)
  // An explicit opt-in allows more local optimizer steps on tiny partitions.
  // Use one policy for the group. Never repeat the network payload or multiply
  // an example's weight in the global average. Older workers keep one pass.
  const passes=s.optimize && nodes.every(n=>n.maxPasses===5)
    ? Math.floor(5/Math.ceil(MAX_NODES/nodes.length)) || 1 : 1
  s.passes=passes
  s.mixed=false
  s.splits ??= []
  const previous=s.history.at(-1).correct
  const {sizes,forecast}=simulate(nodes.map(n=>({
    cache:n.cache, observations:n.observations?.filter(row=>(row.passes??1)===passes),
  })),{memory:s.memory||[],splits:s.splits,passes,previous,target:s.target})
  s.status="training"
  s.partial=null
  s.released=0
  s.round++
  s.plannedAt=now
  // Only compare quality to runs with exactly the same sequence of index
  // splits and preceding score. Anonymous worker names do not enter the key.
  s.splits.push((passes>1 ? passes+"x:" : "")+sizes.join(","))
  const key=s.splits.join("/")+":"+previous
  const comparable=!/late:|:mixed/.test(key)
  const evidence=comparable ? (s.memory || []).filter(row=>row.key===key).slice(-8) : []
  if (evidence.length>=2) {
    record(s,now,"Estimé la próxima evaluación","Encontré "+evidence.length+" rondas comparables.")
    s.history.at(-1).next={expected:Math.round(median(evidence.map(row=>row.correct))),seen:evidence.length}
  }
  s.memoryKey=comparable ? key : null
  s.forecasts ??= []
  if (forecast) s.forecasts.push({...forecast,round:s.round,slots:nodes.map(n=>n.slot)})
  for(const n of s.nodes) n.samples=0
  let start=0
  s.tasks=nodes.map((n,i)=>{
    const part = indices.slice(start,start+sizes[i])
    start+=sizes[i]
    return {indices:part, start:start-sizes[i], passes, preferred:n.id, reserveUntil:now+8_000}
  })
  const split = nodes.length<=4 ? nodes.map((n,i)=>n.name+" · "+sizes[i]).join(" / ") :
    nodes.length+" nodos · "+EXAMPLES+" mensajes"
  const why = nodes.length===1 ? "Hay un solo nodo disponible." :
    !forecast ? "Estoy midiendo la velocidad de los nodos con un reparto parejo." :
    forecast.choice.reason==="quality" ? "Elegí el reparto que obtuvo "+forecast.choice.expectedCorrect+
      " de 40 aciertos frente a "+forecast.choice.alternativeCorrect+" en rondas comparables. Voy a verificar el resultado." :
    forecast.choice.confirmDelay ? "Mantengo el reparto parejo. Voy a comprobar si se repite la demora de entrega." :
    forecast.expected===forecast.equal ? "Un reparto parejo es la opción más estable según las últimas mediciones." :
    "Elegí entre "+forecast.candidates+" repartos posibles según los tiempos y la variación de cada nodo."
  record(s,now,"Ronda "+s.round+" · "+split,why+(passes>1 ?
    " Cada nodo hace "+passes+" pasadas locales por lote antes de enviar un único ajuste." : ""))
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
function decodeAdapter(value) {
  requireThat(typeof value==="string" && value.length===4*Math.ceil(SIZE/3))
  const bytes=Buffer.from(value,"base64")
  requireThat(bytes.length===SIZE && bytes.toString("base64")===value)
  for(let i=0;i<SIZE;i+=4) requireThat(Number.isFinite(bytes.readFloatLE(i)))
  return bytes
}

// Store one FP64 weighted sum across all accepted tasks. A cold coordinator
// can recover the round from the same conditional write as the task receipts.
function accumulate(s,t,value) {
  const sum = s.partial ? Buffer.from(s.partial,"base64") : Buffer.alloc(SIZE*2)
  requireThat(sum.length===SIZE*2,503)
  function add(task,adapter) {
    const bytes=decodeAdapter(adapter)
    const count=task.indices.length
    for(let i=0;i<SIZE;i+=4) {
      sum.writeDoubleLE(sum.readDoubleLE(2*i)+bytes.readFloatLE(i)*count,2*i)
    }
    task.update=true
  }
  // A deployment can happen midway through a legacy round.
  for(const task of s.tasks) if(typeof task.update==="string") add(task,task.update)
  add(t,value)
  if(!s.tasks.every(task=>task.update)) {
    s.partial=sum.toString("base64")
    return null
  }
  const out=Buffer.alloc(SIZE)
  for(let i=0;i<SIZE;i+=4) out.writeFloatLE(sum.readDoubleLE(2*i)/EXAMPLES,i)
  s.partial=null
  return out.toString("base64")
}

function receipt(b) {
  const fp=createHash("sha256")
  fp.update(JSON.stringify([b.lease,b.passes??1,b.seconds,b.loss,Object.hasOwn(b,"correct"),b.correct,
                           Object.hasOwn(b,"adapter")]))
  if(typeof b.adapter==="string") fp.update(b.adapter)
  return fp.digest("hex")
}

function leasedTask(s,now,b) {
  const task=s.tasks.find(t=>assigned(t,b.id)?.lease===b.lease && b.lease)
  const assignment=task && assigned(task,b.id)
  requireThat(assignment && assignment.until>now,409)
  return {task,assignment}
}
function pulse(s,now,b) {
  const {assignment:t}=leasedTask(s,now,b)
  requireThat(t.pulse,409)
  if(now>t.lastPulse) {
    t.lastPulse=now
    t.until=Math.min(t.sent+LEASE,now+GRACE_MS)
    s.nodes.find(n=>n.id===b.id).seen=now
  }
  return {accepted:true}
}

function accept(s,now,b) {
  const n=s.nodes.find(n=>n.id===b.id)
  if(n?.receipt && n.receipt===receipt(b)) return {accepted:true,duplicate:true}
  const {task:t,assignment}=leasedTask(s,now,b)
  requireThat(Number.isFinite(b.seconds) && b.seconds>0 && b.seconds<=120 &&
    Number.isFinite(b.loss) && b.loss>=0 && b.loss<1e6)
  requireThat((b.passes===undefined ? 1 : b.passes)===(t.passes??1),422)
  if(n.verified) n.receipt=receipt(b)
  n.seen=now
  if(t.backup) {
    // The conditional write commits a single winner. Both attempts refer
    // to the same partition, so accumulation and coverage still run once.
    const replacement=assignment===t.backup
    const loser=replacement ? t : t.backup
    const other=s.nodes.find(node=>node.id===loser.worker)
    if(other) {
      other.cache=null
      if(replacement && now-loser.lastPulse>=PULSE_SECONDS*2000) other.left=true
    }
    if(replacement) Object.assign(t,t.backup)
    else t.originalWon=true
    delete t.backup
    record(s,now,"Acepté el lote de "+n.name,"Cerré las dos reservas. El lote cuenta una sola vez.")
  }
  t.lease=null
  if (s.status==="evaluating") {
    requireThat(!Object.hasOwn(b,"adapter"))
    n.cache=null
    evaluate(s,now,b)
  } else {
    requireThat(!Object.hasOwn(b,"correct"))
    const combined=accumulate(s,t,b.adapter)
    const compute=Math.max(.01,b.seconds)
    const from=t.reassigned ? t.sent : (s.plannedAt ?? t.sent)
    const count=t.indices.length
    const start=t.start ?? indices.indexOf(t.indices[0])
    const cached=n.cache?.start===start && n.cache.count===count
    n.cache={start,count}
    // A replacement batch informs compute time under the reduced group,
    // but waiting for its former lease to expire is not a network sample.
    const row={count,compute,passes:t.passes??1,total:Math.max(compute,(now-from)/1000),
      cached,peers:t.peers??s.tasks.length,extra:n.samples>0}
    n.observations=[...(n.observations || []).filter(r=>(r.passes??1)===row.passes),row].slice(-5)
    // Keep the replay in commit order even when several replacements
    // complete in a different order than their original ranges.
    t.measurement={slot:n.slot,order:s.tasks.filter(p=>p.update).length,...row}
    n.speed=count/compute
    n.samples+=t.indices.length
    if(combined!==null) {
      const prediction=s.forecasts?.at(-1)
      if(prediction?.round===s.round) prediction.actual=Math.max(0,(now-s.plannedAt)/1000)
      // The original indices survive every attempt. Commit one contribution
      // per part and retain a small receipt after discarding the raw updates.
      const used=s.tasks.flatMap(part=>part.indices)
      requireThat(used.length===EXAMPLES && new Set(used).size===EXAMPLES &&
        used.every(index=>integer(index,0,EXAMPLES-1)),503)
      const attempts=s.tasks.reduce((total,part)=>total+(part.attempts??1),0)
      s.roundStats={
        samples:used.length,parts:s.tasks.length,attempts,
        reassigned:attempts-s.tasks.length-s.tasks.filter(p=>p.originalWon || p.failedBackup).length,
        earlyRescue:s.tasks.some(p=>p.assisted),
        recoverySeconds:Math.max(...s.tasks.map(p=>p.recoverySeconds??0)),
        trainSeconds:s.plannedAt==null ? null : Math.max(0,(now-s.plannedAt)/1000),
        measurements:s.tasks.flatMap(p=>p.measurement ? [p.measurement] : [])
          .sort((a,b)=>a.order-b.order),
        sizes:s.tasks.map(p=>p.indices.length)
      }
      s.current=combined
      s.tasks=[{}]
      s.status="evaluating"
      record(s,now,"Combiné los ajustes","Ponderé cada aporte por su cantidad de ejemplos. Ahora compruebo el resultado con 40 consultas aparte.")
    }
  }
  return {accepted:true}
}

// A worker may join after the initial split. Divide only work that has not
// been dispatched. Leave in-flight leases and accepted contributions intact.
function sharePending(s,available,now,id) {
  if(s.status!=="training") return null
  const source=available.filter(t=>t.sent==null && !t.returned && t.indices.length>=2*BATCH)
    .sort((a,b)=>b.indices.length-a.indices.length)[0]
  if(!source) return null
  const rows=source.indices.splice(Math.ceil(source.indices.length/(2*BATCH))*BATCH)
  const task={indices:rows,start:indices.indexOf(rows[0]),passes:source.passes??1,preferred:id,reserveUntil:now}
  s.tasks.push(task)
  interrupted(s)
  // The new partition no longer matches this or subsequent quality forecasts.
  s.memoryKey=null
  delete s.history.at(-1).next
  if(s.splits?.length) s.splits[s.splits.length-1]="late:"+s.tasks.map(t=>t.passes+"x"+t.indices.join(".")).join(",")
  record(s,now,"Se sumó otro nodo","Le asigné "+rows.length+" mensajes que todavía no se habían enviado.")
  return task
}

// Only an idle, compatible participant that has already contributed may
// start one extra attempt in a round. A slow but responsive node keeps its
// job. In a race the original remains valid until a result is committed.
function rescue(s,now,node) {
  const f=s.forecasts?.at(-1)
  if(s.status!=="training" || !node.samples || !node.verified ||
     !f || f.round!==s.round || f.interrupted || f.actual!=null ||
     now-s.plannedAt < (f.expected+1)*1000) return null
  const silent=PULSE_SECONDS*2000+1000
  const t=s.tasks.find(t=>t.lease && t.pulse && !t.update && !t.backup &&
    !t.assisted && now-t.lastPulse>=silent && (t.passes??1)<=node.maxPasses &&
    s.nodes.some(n=>n.id===t.worker && n.verified))
  if(!t) return null
  t.backup={lease:token(),worker:node.id,sent:now,pulse:true,lastPulse:now,
    until:now+GRACE_MS,reassigned:true,recoverySeconds:(now-t.lastPulse)/1000,
    peers:s.nodes.filter(n=>n.id!==t.worker && online(s,n,now)).length}
  t.attempts=(t.attempts??1)+1
  t.assisted=true
  s.released=(s.released||0)+1
  interrupted(s)
  record(s,now,"Adelanté el relevo con "+node.name,
    "La ronda superó la previsión y faltan dos señales. Aceptaré el primer resultado válido de este lote.")
  return t
}

function offer(s,now,id,verified,maxPasses,heartbeats) {
  let node=s.nodes.find(n=>n.id===id)
  const joining=!node || !online(s,node,now)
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
  node.verified=verified
  node.maxPasses=maxPasses
  if(active(s)) node.participating=s.run
  let t=s.tasks.find(t=>assigned(t,id))
  if(t) requireThat((t.passes??1)<=maxPasses,422)
  if(!t) {
    const available=s.tasks.filter(t=>!t.lease && !t.update)
    t=available.find(t=>t.preferred===id) || available.find(t=>!t.preferred || now>=t.reserveUntil)
    if(!t && joining) t=sharePending(s,available,now,id)
    if (t) {
      const retry=t.sent!=null || (t.preferred && t.preferred!==id) || t.returned
      if(retry) {
        interrupted(s)
        t.reassigned=true
        if(s.status==="training") s.released=(s.released||0)+1
      }
      if((t.passes??1)>maxPasses) {
        // An older replacement can still complete a lease. Keep the exception
        // visible and exclude this mixed recipe from quality predictions.
        t.passes=1
        s.mixed=true
        interrupted(s)
        s.memoryKey=null
        delete s.history.at(-1).next
        if(s.splits?.length) s.splits[s.splits.length-1]+=":mixed"
        record(s,now,"Un lote usará una pasada","El nodo de reemplazo tiene una versión anterior.")
      }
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
  if(!t && heartbeats) t=rescue(s,now,node)
  const job=t && assigned(t,id)
  // A new Mac joining after an earlier run can wait for the next goal.
  const status = !active(s) && node.participating!==s.run ? "idle" : s.status
  return {status,run:s.run,wait:active(s)?1.5:7,job:t ? {
    ...(verified ? {revision:REVISION,corpus:CORPUS} : {}),
    ...(t.passes>1 ? {passes:t.passes} : {}),
    lease:job.lease,kind:s.status==="training"?"train":"evaluate",round:s.round,
    ...(t.indices ? {indices:t.indices} : {}),...(job.pulse ? {pulse:PULSE_SECONDS} : {}),adapter:s.current,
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
    this.pending=[]
    this.running=false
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
        for(const n of s.nodes) { release(s,now,n.id); n.left=true; delete n.receipt }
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
        requireThat(b.optimize===undefined || typeof b.optimize==="boolean")
        // Unversioned v1 records used the same pinned model and corpus.
        if(s.recipe && s.recipe!==RECIPE) s.memory=[]
        s.recipe=RECIPE
        Object.assign(s,{optimize:!!b.optimize,passes:1,mixed:false,partial:null,released:0,run:token(),status:"evaluating",round:0,rounds:b.rounds,target:b.target??0,
          history:[],tasks:[{}],current:null,best:null,reason:null,decisions:[],forecasts:[],splits:[],memoryKey:null,roundStats:null})
        s.nodes=s.nodes.filter(n=>online(s,n,now))
        for(const n of s.nodes) { n.samples=0; n.participating=s.run; delete n.receipt }
        if(s.nodes.some(n=>online(s,n,now))) record(s,now,"Preparé la evaluación inicial","Voy a medir los aciertos antes de ajustar el modelo.")
        else record(s,now,"Guardé el objetivo","Espero una Mac disponible para evaluar el modelo base. Podés cerrar el panel.")
        break
      case "stop":
        requireThat(active(s),409)
        interrupted(s)
        Object.assign(s,{status:"stopped",tasks:[],current:null,partial:null,reason:"stopped"})
        for(const n of s.nodes) delete n.receipt
        record(s,now,"Detuve el entrenamiento","Se cancelaron los lotes pendientes por pedido del equipo.")
        break
      case "poll":
        requireThat(b.revision===REVISION,422)
        if(Object.hasOwn(b,"corpus")) {
          requireThat(b.corpus?.train===CORPUS.train && b.corpus?.eval===CORPUS.eval &&
                      Object.keys(b.corpus).length===2,422)
        }
        requireThat(b.maxPasses===undefined || (b.maxPasses===5 && b.corpus),422)
        return offer(s,now,b.id,!!b.corpus,b.maxPasses??1,b.heartbeat===true)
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
    requireThat(this.pending.length<64,503)
    return new Promise((resolve,reject)=>{
      this.pending.push({key,b,resolve,reject})
      if(!this.running) {
        this.running=true
        queueMicrotask(()=>this.drain())
      }
    })
  }
  // Concurrent requests on a warm instance share a single read and CAS.
  // Across instances the ETag is still authoritative. No receipt is issued
  // until the entire group has been read back or durably written.
  async drain() {
    while(this.pending.length) {
      const group=this.pending.splice(0,MAX_NODES+1)
      try {
        const replies=await this.transaction(group)
        group.forEach(({resolve,reject},i)=>{
          const {value,error}=replies[i]
          if(error) reject(error)
          else resolve(value)
        })
      } catch(error) {
        for(const request of group) request.reject(error)
      }
    }
    this.running=false
  }
  async transaction(group) {
    for(let attempt=0;attempt<MAX_NODES+4;attempt++) {
      const {value,etag}=await this.store.load()
      let s=value??initial()
      requireThat(s.version===1 || s.version===2,503)
      const before=JSON.stringify(s)
      const replies=group.map(({key,b})=>{
        // Isolate a malformed result from its valid neighbors. Immutable
        // Base64 strings can be shared without copying a full adapter per poll.
        const {partial,current,best,...control}=s
        const next={...structuredClone(control),partial,current,best}
        try {
          const value=this.act(next,key,b,this.clock())
          s=next
          return {value}
        } catch(error) {
          if(error instanceof ProtocolError) return {error}
          throw error
        }
      })
      if(before===JSON.stringify(s)) return replies
      // A v1 server must not interpret an accumulated sum as a raw adapter.
      s.version=s.partial || s.nodes.length>4 || (active(s) && s.optimize) ? 2 : 1
      if(await this.store.save(s,etag)) return replies
      // A different coordinator won. Retry against the new version, with
      // bounded jitter so multiple cold instances do not repeatedly collide.
      if(attempt>0) await new Promise(resolve=>setTimeout(resolve,
        1+Math.floor(Math.random()*Math.min(120,2**attempt))))
    }
    throw new ProtocolError(503)
  }
}
