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

export function overview(s) {
  const first = s.history[0], last = s.history.at(-1)
  const diff = last ? (last.accuracy-first.accuracy)*100 : 0
  const items = [
    ["Laptop", "Active nodes", online(s).length, `<span class="live"><span class="dot"></span>${s.mode==="vpn" ? "Private network" : "1 machine"}</span>`],
    ["Layers3", "Rounds", `${s.round} <small>/ ${s.rounds}</small>`,
     `<span class="steps">${Array.from({length:s.rounds}, (_,i)=>`<b class="${i < s.history.length-1 ? 'filled' : ''}"></b>`).join("")}</span>`],
    ["Target","Accuracy",last ? pct(last.accuracy) : "—", !last ? "" :
      `<span class="delta ${diff<0?'negative':''}">${diff>0?'+':''}${num(diff)} pp</span>`],
    ["Timer","Elapsed time",clock(s.elapsed), ""]
  ]
  return items.map(([symbol,label,value,extra])=>`<div class="metric"><div class="caption">${icon(symbol)}${label}</div><div class="reading">${value} ${extra}</div></div>`).join("")
}

export function network(s) {
  const nodes = online(s)
  const count = nodes.length
  const hub = count === 1 ? 27 : 50
  const rows = Math.ceil(count / 2)
  const links = [], cards = []
  const states = {ready:"Ready",training:"Training",done:"Done"}
  for (const [i,node] of nodes.entries()) {
    const right = count === 1 || i % 2 === 1
    const sideCount = right && count > 1 ? Math.floor(count/2) : rows
    const x = count === 1 ? 73 : right ? 82 : 18
    const y = 50 + (Math.floor(i/2) - (sideCount-1)/2) * Math.min(44,96/sideCount)
    const direction = right ? 1 : -1
    const start = x - direction * 14
    const port = hub + direction * 5
    const path = `M${x},${y} H${start} C${hub+direction*10},${y} ${hub+direction*13},50 ${port},50 H${hub}`
    const live = s.status === "training" && node.status === "training"
    links.push(`<path d="${path}"/>`)
    if (live) links.push(`<path d="${path}" class="net-flow"/>`)
    const status = states[node.status] || "Connected"
    const chip = String(node.chip || "").replace(/^Apple /,"")
    const detail = node.samples > 0 ? num(node.samples,0)+(node.samples===1?" sample":" samples") : chip
    const title = [node.name,node.chip,status,node.samples > 0 ? detail : ""].filter(Boolean).join(" · ")
    cards.push(`<div role="listitem" class="net-node ${right?"net-right":"net-left"}${live?" net-live":""}"
      style="left:${x}%;top:${y}%" title="${esc(title)}">
      ${icon("Cpu")}<div><strong>${esc(node.name)}</strong>
      <span><i></i>${status}${detail?`<small> · ${esc(detail)}</small>`:""}</span></div></div>`)
  }
  return `<div class="net-diagram${count===1?" net-pair":""}" style="--net-rows:${rows}">
    <svg class="net-routes" aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">${links.join("")}</svg>
    <div class="net-hub" style="left:${hub}%">
      <svg viewBox="0 0 36 36" aria-hidden="true">
        <path fill="white" d="M2 32V5l7 9v18zM34 4v27l-7-9V4zM5 4h9l17 28h-9z"/>
        <path fill="#4ba2ff" d="M17 4h7v10z"/>
      </svg>
      <span>Coordinator</span>
    </div>
    ${count?`<div role="list" aria-label="Connected training nodes">${cards.join("")}</div>`:'<p class="net-empty">Waiting for nodes…</p>'}
    </div>`
}

export function roster(s) {
  const states = {ready:"Ready",training:"Training",done:"Completed",offline:"Offline"}
  const total = s.samples
  return s.workers.map(w=>`<tr>
    <td><div class="machine">${icon("Laptop")}<strong>${esc(w.name)}</strong></div></td><td>${esc(w.chip)}</td>
    <td><span class="pill ${w.status}"><b class="dot"></b>${states[w.status]}</span></td>
    <td>${w.samples ? `<div class="load">${num(w.samples,0)} <span><i style="width:${100*w.samples/total}%"></i></span></div>` : "—"}</td>
    <td>${w.seconds ? num(w.seconds,2)+" s" : "—"}</td><td>${w.loss!=null?num(w.loss,4):"—"}</td>
    </tr>`).join("") || '<tr><td colspan="6">No nodes connected yet.</td></tr>'
}

export function plot(s,series) {
  const rows = s.history
  if (!rows.length) return `<div class="empty">${icon("Activity")}<strong>${active(s)?"Evaluating the base model…":"No results yet"}</strong>The first round compares the fine-tuned model with the base model.</div>`
  const accuracy = series === "accuracy"
  const ceiling = accuracy ? 1 : Math.max(.4,Math.ceil(Math.max(...rows.map(d=>d.loss))*2)/2)
  const coords = rows.map(d=>[d.round/s.rounds*100,100-100*d[series]/ceiling])
  const path = "M"+coords.map(([x,y])=>x+","+y).join(" L")
  const format = value => accuracy?pct(value):num(value,3)
  const ticks = Array.from({length:5},(_,i)=>`<div class="gridline" style="top:${25*i}%"><span>${format(ceiling*(4-i)/4)}</span></div>`)
  const labels = Array.from({length:s.rounds+1},(_,i)=>`<span class="xaxis" style="left:${100*i/s.rounds}%">${i||"Base"}</span>`)
  const dots = coords.map(([x,y],i)=>{
    const title = `${i?"Round "+i:"Base"} · ${format(rows[i][series])}`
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
