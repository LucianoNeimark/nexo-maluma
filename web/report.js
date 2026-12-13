export const icon = name => `<svg aria-hidden="true" class="icon"><use href="/icons.svg#${name}"/></svg>`
export const esc = value => String(value).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;")
export const num = (v, decimals=1) => Number.isFinite(v) ? v.toLocaleString("en-US", {maximumFractionDigits:decimals}) : "—"
export const pct = v => Number.isFinite(v) ? num(v*100)+"%" : "—"
export const active = s => ["training","evaluating"].includes(s.status)
export const online = s => s.workers.filter(w => w.status !== "offline")
function clock(time) {
  if (!Number.isFinite(time)) return "—"
  const units = [Math.floor(time / 60) % 60, Math.floor(time % 60)]
  if (time >= 3600) units.unshift(Math.floor(time / 3600))
  return units.map(v=>String(v).padStart(2,"0")).join(":")
}

// Keep number formatting in the other views independent of the Spanish cluster.
export const numero = (v, decimals=1) => Number.isFinite(v) ? v.toLocaleString("es-AR", {maximumFractionDigits:decimals}) : "—"
export const porcentaje = v => Number.isFinite(v) ? numero(v*100)+"%" : "—"

export function overview(s) {
  const last = s.history.at(-1)
  const items = [
    ["Laptop", "Nodos en línea", online(s).length, `<span class="live"><span class="dot"></span>${s.mode==="vpn" ? "Red privada" : "Una Mac"}</span>`],
    ["Layers3", "Rondas", `${s.round} <small>/ ${s.rounds}</small>`,
     `<span class="steps">${Array.from({length:s.rounds}, (_,i)=>`<b class="${i < s.history.length-1 ? 'filled' : ''}"></b>`).join("")}</span>`],
    ["Target","Aciertos",porcentaje(last?.accuracy), !Number.isInteger(last?.correct) ? "" :
      `<span class="live">${numero(last.correct,0)} de ${numero(last.total,0)}</span>`],
    ["Timer","Tiempo transcurrido",clock(s.elapsed), ""]
  ]
  return items.map(([symbol,label,value,extra])=>`<div class="metric"><div class="caption">${icon(symbol)}${label}</div><div class="reading">${value} ${extra}</div></div>`).join("")
}

// The coordinator counts accepted examples, not the size of a pending lease.
// During baseline evaluation a previous run's worker counters can still be present.
function nodeInfo(s, node) {
  const live = s.status === "training" && node.status === "training"
  const started = s.round > 0 && s.status !== "idle"
  const last = s.history?.at(-1)
  const recorded = started && node.id && last?.round === s.round && Array.isArray(last.contributions)
    ? last.contributions.filter(c=>c.worker === node.id).reduce((sum,c)=>sum+c.samples,0) : 0
  const samples = started && Number.isInteger(node.samples) && node.samples>0 ? node.samples : recorded
  const offline = node.status === "offline"
  const done = !offline && !live && (samples>0 || started && node.status === "done")
  const status = offline ? "Sin conexión" : live ? "Entrenando" : done ? "Recibido" : "Listo"
  return {live, done, status, samples}
}

export const nodeName = w => w.name.replace(/^Node (\d+)$/, "Nodo $1")
export function network(s) {
  const nodes = online(s)
  const count = nodes.length
  const hub = count === 1 ? 27 : 50
  const rows = Math.ceil(count / 2)
  const links = [], cards = []
  const phase = {training:"Ronda "+numero(s.round), evaluating:s.round ? "Evaluando" : "Modelo base",
    completed:"Finalizado", stopped:"Detenido", failed:"Interrumpido"}[s.status]
  for (const [i,node] of nodes.entries()) {
    const right = count === 1 || i % 2 === 1
    const sideCount = right && count > 1 ? Math.floor(count/2) : rows
    const x = count === 1 ? 73 : right ? 82 : 18
    const y = 50 + (Math.floor(i/2) - (sideCount-1)/2) * Math.min(44,96/sideCount)
    const direction = right ? 1 : -1
    const start = x - direction * 14
    const port = hub + direction * 5
    const path = `M${x},${y} H${start} C${hub+direction*10},${y} ${hub+direction*13},50 ${port},50 H${hub}`
    const {live, done, status, samples} = nodeInfo(s,node)
    links.push(`<path d="${path}" class="${done?"net-sent":live?"net-working":"net-ready"}"/>`)
    if (live) links.push(`<path d="${path}" class="net-flow" pathLength="100"/>`)
    const chip = String(node.chip || "").replace(/^Apple /,"")
    const detail = samples > 0 ? numero(samples,0)+(samples===1?" ejemplo":" ejemplos") : chip
    const title = [nodeName(node),node.chip,status,samples > 0 ? detail+" en la ronda" : ""].filter(Boolean).join(" · ")
    cards.push(`<div role="listitem" class="net-node ${right?"net-right":"net-left"}${live?" net-live":done?" net-done":""}"
      style="left:${x}%;top:${y}%" title="${esc(title)}" aria-label="${esc(title)}">
      ${icon(live?"Activity":done?"CheckCircle2":"Cpu")}<div><strong>${esc(nodeName(node))}</strong>
      <span><i></i>${status}</span>${detail?`<small>${esc(detail)}</small>`:""}</div></div>`)
  }
  return `<div class="net-diagram${count===1?" net-pair":""}" data-phase="${esc(s.status)}" style="--net-rows:${rows}">
    <svg class="net-routes" aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">${links.join("")}</svg>
    <div class="net-hub" style="left:${hub}%">
      <svg viewBox="0 0 36 36" aria-hidden="true">
        <path fill="white" d="M2 32V5l7 9v18zM34 4v27l-7-9V4zM5 4h9l17 28h-9z"/>
        <path fill="#4ba2ff" d="M17 4h7v10z"/>
      </svg>
      <span>Coordinador${phase && count?`<b>${esc(phase)}</b>`:""}</span>
    </div>
    ${count?`<div role="list" aria-label="Nodos de entrenamiento en línea">${cards.join("")}</div>`:'<p class="net-empty">Esperando nodos…</p>'}
    </div>`
}

export function roster(s) {
  return s.workers.map(w=>{
    const {status, samples, live, done} = nodeInfo(s,w)
    const kind = live ? "training" : done ? "done" : w.status === "offline" ? "offline" : "ready"
    const bar = s.samples>0 ? `<span><i style="width:${Math.min(100,100*samples/s.samples)}%"></i></span>` : ""
    return `<tr>
    <td><div class="machine">${icon("Laptop")}<strong>${esc(nodeName(w))}</strong></div></td><td>${esc(w.chip || "—")}</td>
    <td><span class="pill ${kind}"><b class="dot"></b>${status}</span></td>
    <td>${samples>0 ? `<div class="load">${numero(samples,0)} ${bar}</div>` : "—"}</td>
    <td>${s.round>0 && w.seconds>0 ? numero(w.seconds,2)+" s" : "—"}</td><td>${s.round>0?numero(w.loss,4):"—"}</td>
    </tr>`
  }).join("") || '<tr><td colspan="6">Todavía no se conectó ningún nodo.</td></tr>'
}

export function plot(s,series) {
  const rows = s.history
  if (!rows.length) return `<div class="empty">${icon("Activity")}<strong>${active(s)?"Evaluando el modelo base…":"Todavía no hay resultados"}</strong>Después de cada ronda vas a ver cómo cambia el modelo respecto de la base.</div>`
  const accuracy = series === "accuracy"
  const ceiling = accuracy ? 1 : Math.max(.4,Math.ceil(Math.max(...rows.map(d=>d.loss))*2)/2)
  const coords = rows.map(d=>[d.round/s.rounds*100,100-100*d[series]/ceiling])
  const path = "M"+coords.map(([x,y])=>x+","+y).join(" L")
  const format = value => accuracy?porcentaje(value):numero(value,3)
  const ticks = Array.from({length:5},(_,i)=>`<div class="gridline" style="top:${25*i}%"><span>${format(ceiling*(4-i)/4)}</span></div>`)
  const labels = Array.from({length:s.rounds+1},(_,i)=>`<span class="xaxis" style="left:${100*i/s.rounds}%">${i||"Base"}</span>`)
  const dots = coords.map(([x,y],i)=>{
    const title = `${rows[i].round?"Ronda "+rows[i].round:"Base"} · ${format(rows[i][series])}`
    return `<div class="point ${i===coords.length-1?'final':''}" style="left:${x}%;top:${y}%" tabindex="0" role="img" aria-label="${title}"><span>${title}</span></div>`
  })
  return `<div class="plot">
    ${ticks.join("")}${labels.join("")}
    <svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">
      <defs><linearGradient id="fill" x1="0" y1="0" x2="0" y2="1">
       <stop offset="0" stop-color="#0070f3" stop-opacity=".22"/><stop offset="1" stop-color="#0070f3" stop-opacity=".01"/>
       </linearGradient></defs>
      <path fill="url(#fill)" d="${path} L${coords.at(-1)[0]},100 H0 Z" />
      <path d="${path}" vector-effect="non-scaling-stroke" stroke="#0070f3" stroke-linejoin="round" stroke-width="2.6" fill="none"/>
    </svg>
    ${dots.join("")}</div>`
}

export function project(scores,{volume,inputRate,outputRate,localCost,threshold}) {
  const selected = scores.filter(row=>row.confidence>=threshold/100)
  const count = rows => rows.reduce((acc,r)=>acc+r.tokens,0)*volume/scores.length
  const cost = rows => (count(rows)*inputRate+rows.length/scores.length*volume*outputRate)/1e6
  const saved = cost(selected)
  return {baseCost:cost(scores), saved, projected:cost(scores)-saved+localCost, net:saved-localCost,
    selected:selected.length, correct:selected.filter(r=>r.correct).length, avoidedTokens:count(selected)+volume*selected.length/scores.length}
}
