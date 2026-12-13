import {active, num} from "./report.js"

// Recorded on one M1 Pro, three local processes. Two earlier runs trained
// the predictor. The values below are aggregate results of the third run.
// Round, previous hits, forecast hits, actual hits, forecast seconds, actual seconds.
const demo = [
  [2,18,29,29,3.896,3.221],
  [3,29,35,35,3.115,2.632],
  [4,35,35,35,2.903,2.720],
  [5,35,36,36,2.725,2.724],
  [6,36,35,35,2.697,2.671],
  [7,35,32,32,2.703,2.768],
  [8,32,37,37,2.774,2.954]
].map(([round,before,correct,actual,seconds,actual_seconds])=>
  ({round,before,correct,actual,seconds,actual_seconds,total:40,seen:2}))

const root = document.createElement("section")
root.id = "world-model"
root.className = "panel"
root.setAttribute("aria-labelledby","world-title")
root.innerHTML = `
  <div class="wm-heading">
    <div><h2 id="world-title">World model</h2><span id="wm-source"></span></div>
    <button id="wm-replay" type="button"></button>
  </div>
  <div class="wm-body">
    <div class="wm-chart">
      <div class="wm-legend">Round time <span>Forecast</span><span>Actual</span></div>
      <div id="wm-plot"></div>
    </div>
    <div id="wm-comparison" aria-live="polite"></div>
  </div>
  <div class="wm-note"><span id="wm-note"></span><a href="#producto">Train in Repository ↗</a></div>`
function position() {
  const repository = location.hash === "#producto"
  const target = document.querySelector(repository ? "#flow" : "#overview")
  target.after(root)
  const link = root.querySelector(".wm-note a")
  link.href = repository ? "#entrenamiento" : "#producto"
  link.textContent = repository ? "See cluster ↗" : "Train in Repository ↗"
}
position()
window.addEventListener("hashchange",position)
const byId = id=>root.querySelector("#"+id)
let frames = demo, selected = 5, clock, currentRun, revision, lastPoll = 0, pending = false
let report, members
export const forecastFor = state=>state?.run === currentRun ? report : null
const play = byId("wm-replay")
const plot = byId("wm-plot")
const format = time=>num(time,3)+"\u202fs"

function matrix(label, value, total, style, subtitle) {
  // These are counts. A position in the grid never identifies an example.
  const count = Math.min(total,40)
  const fill = value == null ? 0 : Math.round(count * value/total)
  const cells = Array.from({length:count},(_,i)=>i<fill?"<b></b>":"<i></i>").join("")
  return '<div class="wm-matrix '+style+'"><span>'+label+'</span><strong>'+
    (value == null ? "…" : num(value))+'<small> / '+num(total,0)+'</small></strong>'+
    '<div class="wm-grid" aria-hidden="true">'+cells+'</div><span>'+subtitle+'</span></div>'
}

function choose(index) {
  selected = index
  const d = frames[index]
  for(const [i,button] of [...plot.querySelectorAll("button")].entries())
    button.setAttribute("aria-pressed",String(i===index))
  const diff = d.actual == null ? null : d.actual-d.before
  const arrow = '<span class="wm-arrow" aria-hidden="true">→</span>'
  byId("wm-comparison").innerHTML =
    '<div class="wm-round">Validation · Round '+num(d.round,0)+'</div><div class="wm-sequence">'+
    matrix("Round "+num(d.round-1,0),d.before,d.total,"past","Before")+arrow+
    matrix("Forecast",d.correct,d.total,"expected",format(d.seconds))+arrow+
    matrix("Actual",d.actual,d.total,"observed",d.actual == null ? "Waiting" : format(d.actual_seconds))+
    '</div>'
  const change = diff === 0 ? "Same score" : num(Math.abs(diff))+(diff>0 ? " more correct" : " fewer correct")
  byId("wm-note").textContent = num(d.seen,0)+" prior runs · "+(diff===null ? "Waiting for the next result" :
    change+" · "+format(Math.abs(d.seconds-d.actual_seconds))+" error")
}

function draw() {
  const n = frames.length
  const values = frames.flatMap(d=>[d.seconds,d.actual_seconds]).filter(Number.isFinite)
  const low = Math.max(0,Math.min(...values))
  const high = Math.max(...values)
  const tick = Math.max(.1,Math.ceil((high-low)*5)/10)
  const base = Math.floor(low/tick)*tick
  const x = i=>(i+.5)/n*100
  const y = v=>96-(v-base)/(3*tick)*90
  function line(key) {
    const points = frames.map((d,i)=>Number.isFinite(d[key]) ? [x(i),y(d[key])] : null).filter(Boolean)
    if(!points.length) return ""
    const route = points.map(p=>p.join(",")).join(" ")
    const marks = points.map(([a,b])=>'<i style="left:'+a+'%;top:'+b+'%"></i>').join("")
    return '<div class="wm-line '+key+'" aria-hidden="true">'+
      '<svg preserveAspectRatio="none" viewBox="0 0 100 100"><polyline points="'+route+'"/></svg>'+marks+'</div>'
  }
  const grid = Array.from({length:4},(_,i)=>{
    const v = base+i*tick
    return '<div class="wm-rule" style="top:'+y(v)+'%"><span>'+num(v)+'s</span></div>'
  }).join("")
  const buttons = frames.map(d=>'<button type="button" aria-label="Round '+num(d.round,0)+'"><span>'+
    num(d.round,0)+'</span></button>').join("")
  plot.innerHTML = grid+line("seconds")+line("actual_seconds")+
    '<div class="wm-select" role="group" aria-label="Select a round">'+buttons+'</div>'
  byId("wm-source").textContent = frames===demo ? "Recorded demo · One Mac, three nodes" :
    frames.at(-1).actual == null ? "Live forecast · Same group" : "Your run · Data parallel"
  play.hidden = n < 2
  choose(selected)
}

function stop() {
  clearInterval(clock)
  clock = null
  play.innerHTML = '<span aria-hidden="true">▶</span> Replay rounds'
}
play.onclick = ()=>{
  if(clock) { stop(); return }
  choose(0)
  play.innerHTML = '<span aria-hidden="true">Ⅱ</span> Pause replay'
  clock = setInterval(()=>{
    if(document.hidden || root.closest("[hidden]")) { stop(); return }
    choose(selected+1)
    if(selected === frames.length-1) stop()
  },1750)
}
plot.onclick = event=>{
  const button = event.target.closest("button")
  if(button) { stop(); choose([...plot.querySelectorAll("button")].indexOf(button)) }
}
plot.onkeydown = event=>{
  if(!["ArrowRight","ArrowLeft"].includes(event.key)) return
  event.preventDefault()
  stop()
  const index = [...plot.querySelectorAll("button")].indexOf(event.target)
  choose((index + (event.key==="ArrowRight"?1:-1) + frames.length)%frames.length)
  plot.querySelectorAll("button")[selected].focus()
}

function setFrames(steps) {
  const key = steps?.length ? JSON.stringify(steps) : ""
  if(key===revision) return
  revision = key
  stop()
  frames = key ? steps : demo
  selected = key ? frames.length-1 : 5
  draw()
}
setFrames(null)

export async function updateForecast(state, api) {
  const roster = JSON.stringify((state?.workers || [])
    .filter(w=>w.status !== "offline" && w.enabled !== false).map(w=>w.id).sort())
  if(currentRun !== state?.run || roster !== members) {
    currentRun = state?.run
    members = roster
    lastPoll = 0
    report = null
    setFrames(null)
  }
  // A recording must never stand in for a forecast of an active job.
  root.hidden = !state || (active(state) && frames===demo)
  if(!state || !state.run || !state.task_id || !state.checkpoint || state.mode!=="local" ||
     !state.capabilities?.product || document.hidden || !["#entrenamiento","#producto"].includes(location.hash) ||
     pending || performance.now()<lastPoll) return
  pending = true
  lastPoll = performance.now() + (active(state)?800:4500)
  try {
    const data = await api("product/forecast",{})
    if(state.run!==currentRun || roster!==members) return
    report = data.run===currentRun ? data.dynamics : null
    const steps = report?.steps
    setFrames(Array.isArray(steps) ? steps : null)
    root.hidden = active(state) && frames===demo
  } catch {
    if(state.run===currentRun) {
      report = null
      setFrames(null)
      root.hidden = active(state)
    }
  } finally { pending = false }
}
