import {esc, icon, online, pct, num} from "./report.js"
import {canLocate, estimatedPlace, locateDevice, pickCity, placeName, placeSource} from "./places.js"

const byId = id => document.getElementById(id)
const filters = document.querySelectorAll("[data-log]")
const display = {training:"Training", evaluating:"Evaluating", ready:"Idle", done:"Update received", offline:"Offline", completed:"Complete", failed:"Failed", stopped:"Stopped", idle:"Idle"}
let state, selected = "nodes", signature

// Only manual choices persist in this tab. Local workers share the same machine.
const localPlaces = new Map()
const isLocal = n => n.local === true || (n.local === undefined && state?.mode === "local")
const placeKey = n => isLocal(n) ? "local" : "device:" + (n.device_id || n.id)
let focused, lastPoints, devicePlace, checkedPermission = false
const pin = '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.8"/></svg>'
function manualPlace(key) {
  if (!localPlaces.has(key)) {
    localPlaces.set(key,null)
    try {
      const city = JSON.parse(sessionStorage.getItem("nexo:city:" + key))
      if (city && !city.source && typeof city.name === "string" && typeof city.country === "string" &&
          Number.isFinite(city.lat) && Math.abs(city.lat)<=90 &&
          Number.isFinite(city.lon) && Math.abs(city.lon)<=180) localPlaces.set(key,city)
    } catch { /* In private browsing the in-memory map is enough. */ }
  }
  return localPlaces.get(key)
}

function placeFor(node) {
  return manualPlace(placeKey(node)) || (isLocal(node) && devicePlace) || estimatedPlace(node.location)
}

// Query permission only for a local node and never prompt on page load.
async function locateIfAllowed() {
  const needed = () => state?.workers?.some(isLocal) && !manualPlace("local")
  if(checkedPermission || !needed() || !canLocate() || !navigator.permissions?.query) return
  checkedPermission = true
  try {
    const permission = await navigator.permissions.query({name:"geolocation"})
    permission.onchange = ()=>{
      if(permission.state !== "granted" && devicePlace) {
        devicePlace = undefined
        draw()
        showPlaces()
      }
    }
    if(permission.state !== "granted" || !needed() || devicePlace) return
    const place = await locateDevice()
    if(permission.state !== "granted" || !needed()) return
    devicePlace = place
    draw()
    showPlaces()
  } catch { /* Explicit permission and manual selection remain available. */ }
}

function showPlaces(force = false) {
  const cities = new Map()
  for (const n of state?.workers || []) {
    const city = placeFor(n)
    if (!city) continue
    const key = [city.source,city.lat,city.lon].join(",")
    if (!cities.has(key)) cities.set(key, {...city, total:0})
    const point = cities.get(key)
    point.total++
    point.active ||= n.status !== "offline"
    point.training ||= n.status === "training"
    point.focus ||= placeKey(n) === focused
  }
  const points = [...cities.values()].sort((a,b)=>Number(b.focus)-Number(a.focus))
  const signature = JSON.stringify(points)
  if (!force && lastPoints === signature) return
  lastPoints = signature
  const first = points[0]
  byId("map-caption").textContent = first ? [placeSource(first),first.country].filter(Boolean).join("  /  ") : "Fig. 01  /  Network illustration"
  art.setAttribute("aria-label",first ? "Node locations: " +
    points.map(p=>placeSource(p)+" · "+placeName(p)+" ×"+p.total).join(". ") :
    "Illustration of a network connecting nodes around the world")
  for(const p of points) {
    if(p.source === "timezone") p.name += " · Time zone estimate"
    if(p.source === "device" && !p.country) p.name = "Approximate device location"
  }
  art.dispatchEvent(new CustomEvent("locations",{detail:points}))
}

function nodeRow(n) {
  const place = placeFor(n)
  const title = place ? placeName(place) : "Set location"
  const detail = place?.source ? placeSource(place) : ""
  const full = detail ? detail+" · "+title : title
  const label = place ? "Show " + full + " on the globe" : "Set location for " + n.name
  return '<div class="log-row log-node"><span class="log-title">'+icon("Cpu")+esc(n.name)+'</span>'+
    '<span class="log-detail">'+esc(n.chip || "Unknown processor")+'</span>'+
    '<div class="log-location" data-node="'+esc(n.id)+'"><button data-place="'+(place?"focus":"set")+
    '" aria-label="'+esc(label)+'" title="'+esc(full)+'">'+pin+'<span>'+esc(title)+
    (detail ? '<small>'+esc(detail)+'</small>' : '')+'</span></button>'+
    (place ? '<button data-place="set" aria-label="Edit location for '+esc(n.name)+'" title="Edit location">'+icon("Settings2")+'</button>' : "")+
    '</div><span class="log-value">'+indicator(n.status)+esc(display[n.status] || "Idle")+'</span></div>'
}

byId("board-feed").addEventListener("click", event => {
  const button = event.target.closest("[data-place]")
  if (!button) return
  const id = button.closest("[data-node]").dataset.node
  const node = state?.workers?.find(n=>String(n.id)===id)
  if (!node) return
  const key = placeKey(node)
  if (button.dataset.place === "focus") {
    focused = key
    showPlaces()
    art.scrollIntoView({block:"nearest",behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth"})
    return
  }
  const local = isLocal(node)
  pickCity(local ? "all local nodes on this machine" : node.name, placeFor(node), choice => {
    if(!state?.workers?.some(n=>placeKey(n)===key)) return
    const city = choice?.source ? null : choice
    if(local && choice?.source === "device") devicePlace = choice
    focused = key
    localPlaces.set(key,city)
    try {
      if (city) sessionStorage.setItem("nexo:city:"+key,JSON.stringify(city))
      else sessionStorage.removeItem("nexo:city:"+key)
    } catch { /* Preserve the selection for this session. */ }
    draw()
    showPlaces()
    if(local && !city) locateIfAllowed()
    const target = [...document.querySelectorAll("[data-node]")].find(row=>row.dataset.node===id)
    target?.querySelector("button")?.focus({preventScroll:true})
    if (choice) art.scrollIntoView({block:"nearest",behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth"})
  }, local)
})

function indicator(status) {
  if (status === "ready") return '<i class="idle-mark" aria-hidden="true"></i>'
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
    rows = [...(s.workers || [])].sort((a,b)=>a.name.localeCompare(b.name)).map(nodeRow)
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
  showPlaces()
  signature = undefined
  byId("board-mode").textContent = "Disconnected"
  byId("board-feed").textContent = ""
  byId("log-nodes").textContent = byId("log-rounds").textContent = "—"
}

export function updateBoard(s) {
  const key = JSON.stringify([s.workers,s.history,s.run,s.round,s.status,s.capabilities,s.mode,s.checkpoint,s.available_run,s.candidate_run])
  if(key === signature) return
  signature = key
  // The training panel sorts its roster in place. Keep the map’s focus stable.
  state = {...s, workers:[...(s.workers || [])]}
  showPlaces()
  locateIfAllowed()
  const product = !!s.capabilities?.product
  byId("home-start").href = product ? "#producto" : "#entrenamiento"
  byId("home-start").querySelector("span").textContent = product ? (s.capabilities?.business ? "Train a model" : "Scan a repo") : "View cluster"
  byId("home-engines").hidden = !product
  const count = online({workers:s.workers || []}).length
  byId("board-mode").textContent = s.mode === "vpn" ? "VPN enabled" : "1 machine · Local nodes"
  byId("log-nodes").textContent = count
  byId("log-rounds").textContent = (s.history || []).filter(h=>h.round>0).length
  draw()
}

// The illustration is independent of the live panel and loads only on its page.
const art = byId("globe")
const observer = new IntersectionObserver(entries=>{
  if(!entries.some(e=>e.isIntersecting)) return
  observer.disconnect()
  import("./globe.js").then(m=>{ m.setupGlobe(art); showPlaces(true) }).catch(()=>{
    art.closest("figure").hidden = true
  })
})
observer.observe(art)

// A small tilt keeps the geographical selection anchored while the viewer moves.
if (matchMedia("(hover:hover)").matches) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)")
  art.onpointermove = e => {
    if (reduced.matches) return
    const {left,top,width,height} = art.getBoundingClientRect()
    const x = ((e.clientX-left)/width - .5)*9, y = ((e.clientY-top)/height - .5)*9
    art.style.transform = "perspective(850px) rotateY("+x+"deg) rotateX("+(-y)+"deg)"
  }
  art.onpointerleave = () => { art.style.transform = "" }
}
