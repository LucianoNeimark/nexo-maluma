import {esc, icon, online, pct, num} from "./report.js"

const byId = id => document.getElementById(id)
const filters = document.querySelectorAll("[data-log]")
const display = {training:"Training", evaluating:"Evaluating", ready:"Idle", done:"Update received", offline:"Offline", completed:"Complete", failed:"Failed", stopped:"Stopped", idle:"Idle"}
let state, selected = "nodes", signature

function indicator(status) {
  if (status === "done") return icon("CheckCircle2")
  if (status === "training") return '<i class="running" aria-hidden="true"></i>'
  return ""
}

const line = (symbol,title,detail,value,status) =>
  '<div class="log-row"><span class="log-title">'+icon(symbol)+esc(title)+'</span><span class="log-detail">'+
  esc(detail)+'</span><span class="log-value">'+indicator(status)+esc(value)+'</span></div>'

function draw() {
  if (!state) return
  const s = state
  let rows
  if (selected === "nodes") {
    rows = [...(s.workers || [])].sort((a,b)=>a.name.localeCompare(b.name)).map(n=>
      line("Cpu", n.name, n.chip || "Unknown processor", display[n.status] || "Idle", n.status))
  } else if (selected === "rounds") {
    rows = [...(s.history || [])].reverse().map(h=>line("Layers3",
      h.round === 0 ? "Base model" : "Round "+h.round,
      h.loss==null ? "No loss data" : "Loss "+num(h.loss,3),
      h.accuracy==null ? "—" : pct(h.accuracy)+" accuracy"))
  } else {
    rows = [line("Package", "Qwen2.5 0.5B", "LoRA · 4-bit", display[s.status] || "Idle")]
    if (s.available_run) rows.push(line("Check", "Available adapter", s.available_run.slice(0,12), "Local"))
    if (s.candidate_run && s.candidate_run !== s.available_run)
      rows.push(line("FlaskConical", "Candidate", s.candidate_run.slice(0,12), "Inactive"))
    if (s.checkpoint) rows.push(line("Database","Checkpoint","Round "+s.checkpoint.round,
      s.checkpoint.resumable ? "Resumable" : "Saved"))
  }
  const missing = selected==="nodes" ? "Waiting for the first node to connect." : "Metrics will appear when training starts."
  byId("board-feed").innerHTML = rows.join("") || '<p class="log-empty">'+missing+'</p>'
}

for(const filter of filters) filter.onclick=()=>{
  selected=filter.dataset.log
  for(const button of filters) button.setAttribute("aria-pressed",String(button===filter))
  byId("board-feed").scrollTop = 0
  draw()
}

export function unavailable() {
  state = null
  signature = undefined
  byId("board-mode").textContent = "Disconnected"
  byId("board-feed").textContent = ""
  byId("log-nodes").textContent = byId("log-rounds").textContent = "—"
}

export function updateBoard(s) {
  const key = JSON.stringify([s.workers,s.history,s.run,s.round,s.status,s.capabilities,s.mode,s.checkpoint,s.available_run,s.candidate_run])
  if(key === signature) return
  signature = key
  state = s
  const product = !!s.capabilities?.product
  byId("home-start").href = product ? "#producto" : "#entrenamiento"
  byId("home-start").querySelector("span").textContent = product ? "Scan a repo" : "View cluster"
  byId("home-engines").hidden = !product
  const count = online({workers:s.workers || []}).length
  byId("board-mode").textContent = s.mode === "vpn" ? "VPN enabled" : "1 Mac · Local processes"
  byId("log-nodes").textContent = count
  byId("log-rounds").textContent = (s.history || []).filter(h=>h.round>0).length
  draw()
}

// The illustration is independent of the live panel and loads only on its page.
const art = byId("globe")
const observer = new IntersectionObserver(entries=>{
  if(!entries.some(e=>e.isIntersecting)) return
  observer.disconnect()
  import("./globe.js").then(m=>m.setupGlobe(art)).catch(()=>{
    art.closest("figure").hidden = true
  })
})
observer.observe(art)
