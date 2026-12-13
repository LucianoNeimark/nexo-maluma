// Read the coordinator on this device only after an explicit click.
const byId = id => document.getElementById(id)
const watch = byId("watch")
const statuses = {waiting:"Esperando nodos", training:"Entrenando", recovering:"Recuperando", complete:"Completado", stopped:"Detenido"}
const colors = ["#0055ff", "#202631", "#00947b", "#8152cb", "#b34b08", "#bf385e", "#227a96", "#676626", "#5361ad"]
const number = (value, max=0) => value.toLocaleString("es-AR", {maximumFractionDigits:max})
const count = value => Number.isSafeInteger(value) && value >= 0
const optionalCount = value => value == null || count(value)
const finite = value => typeof value === "number" && Number.isFinite(value)
let session, controller, timer, observing = false
let palette = new Map()

function valid(data) {
  if(!data || typeof data.id !== "string" || !/^[a-f0-9]{16}$/i.test(data.id) ||
      typeof data.status !== "string" || !Object.hasOwn(statuses,data.status) || !count(data.steps) || !count(data.target) ||
      !data.target || data.steps > data.target || !Array.isArray(data.nodes) || data.nodes.length > 64 ||
      !count(data.recoveries) || !optionalCount(data.replicas) || !optionalCount(data.peer_pieces) ||
      !(data.loss == null || finite(data.loss))) return false
  const names = new Set()
  return data.nodes.every(node=>{
    if(!node || typeof node.name !== "string" || !/^(B|N-[a-f0-9]{8})$/i.test(node.name) ||
        names.has(node.name) || typeof node.active !== "boolean" || !count(node.contributions) ||
        !(node.rtt_ms == null || (finite(node.rtt_ms) && node.rtt_ms >= 0))) return false
    names.add(node.name)
    return (node.start === null && node.end === null) ||
      (count(node.start) && count(node.end) && node.start < node.end && node.end <= 24)
  })
}

function element(tag, text) {
  const el = document.createElement(tag)
  if(text != null) el.textContent = text
  return el
}

function status(text, mode) {
  const el = byId("state")
  if(el.textContent !== text) el.textContent = text
  el.dataset.mode = mode
}

function message(text="") {
  byId("message").hidden = !text
  if(byId("message").textContent !== text) byId("message").textContent = text
}

function draw(data) {
  const changed = session && session !== data.id
  if(session !== data.id) palette = new Map([["B",colors[0]]])
  session = data.id
  document.body.classList.add("connected")
  byId("intro").hidden = true
  byId("live").hidden = byId("report").hidden = false
  message(changed ? "Se abrió otra sesión. Ahora ves el nuevo entrenamiento." : "")
  status(statuses[data.status], data.status)
  const now = new Date()
  byId("seen").dateTime = now.toISOString()
  byId("seen").textContent = "Lectura " + now.toLocaleTimeString("es-AR", {hour12:false})
  const values = [
    ["Pasos", number(data.steps)+" / "+number(data.target)],
    ["Pérdida", data.loss == null ? "—" : number(data.loss,5)],
    ["Recuperaciones", number(data.recoveries)],
  ]
  if(data.replicas != null) values.push(["Réplicas", number(data.replicas)])
  if(data.peer_pieces != null) values.push(["Partes entre pares", number(data.peer_pieces)])
  byId("metrics").replaceChildren(...values.map(([name,value])=>{
    const cell = element("div")
    cell.append(element("dt",name),element("dd",value))
    return cell
  }))
  byId("progress").max = data.target
  byId("progress").value = data.steps
  const nodes = data.nodes
  const active = nodes.filter(node=>node.active).length
  byId("count").textContent = number(active)+(active === 1 ? " activo" : " activos")+" de "+number(nodes.length)
  const blocks = Array.from({length:24},()=>element("i"))
  const assigned = nodes.some(node=>node.start != null)
  byId("empty").hidden = assigned
  byId("layers").hidden = !assigned
  const rows = nodes.map(node=>{
    const row = element("div")
    row.className = "node"
    row.setAttribute("role","listitem")
    const name = element("strong"), mark = element("i")
    name.append(mark, document.createTextNode(node.name === "B" ? "B · Coordinadora" : node.name))
    let range = "Sin asignar"
    if(node.start != null) {
      if(!palette.has(node.name)) palette.set(node.name,colors[1+(palette.size-1)%(colors.length-1)])
      mark.style.backgroundColor = palette.get(node.name)
      for(let i=node.start;i<node.end;i++) blocks[i].style.backgroundColor = palette.get(node.name)
      range = node.end === node.start+1 ? "Capa "+(node.start+1) : "Capas "+(node.start+1)+"–"+node.end
    }
    const latency = node.rtt_ms == null ? (node.name==="B" ? "Local" : "RTT —") : "RTT "+number(node.rtt_ms,2)+" ms"
    const contribution = number(node.contributions)+(node.contributions===1 ? " aporte" : " aportes")
    row.append(name, element("b",node.active ? "Activo" : "Inactivo"),
      element("span",range),element("span",latency),element("span",contribution))
    return row
  })
  byId("layers").replaceChildren(...blocks)
  byId("roster").replaceChildren(...rows)
}

function stop(reason="") {
  observing = false
  clearTimeout(timer)
  controller?.abort()
  controller = null
  watch.firstElementChild.textContent = reason ? "Reintentar" : "Volver a consultar"
  if(reason) {
    if(session) status("Sin conexión","offline")
    message(reason + (session ? " Se conserva la última lectura." : ""))
  }
}

async function poll() {
  const request = new AbortController()
  controller = request
  const start = performance.now()
  const limit = setTimeout(()=>request.abort(),4000)
  try {
    const response = await fetch("http://127.0.0.1:18969/status", {
      method:"GET", headers:{"X-Nexo-Monitor":"1"}, credentials:"omit", cache:"no-store",
      redirect:"error", referrerPolicy:"no-referrer", signal:request.signal,
    })
    if(controller !== request) return
    if([401,403,410].includes(response.status)) return stop("La sesión venció o se cerró. Volvé a abrir Coordinar.command.")
    if([204,404].includes(response.status)) return stop("No hay una sesión disponible. Abrí Coordinar.command en esta Mac y volvé a consultar.")
    if(!response.ok) return stop("No se pudo leer el estado en esta Mac.")
    const data = await response.json()
    if(controller !== request) return
    if(!valid(data)) return stop("No se pudo verificar la lectura. Revisá la versión de Nexo.")
    draw(data)
    if(data.status==="complete" || data.status==="stopped") return stop()
    timer = setTimeout(poll, Math.max(0,1000-(performance.now()-start)))
  } catch {
    if(controller === request) stop("No hay conexión con la Mac coordinadora. Comprobá que Coordinar.command siga abierto y que el navegador tenga acceso a la red local.")
  } finally { clearTimeout(limit) }
}

watch.addEventListener("click",()=>{
  if(observing) {
    stop()
    if(session) status("Lectura pausada","paused")
    message(session ? "Se conserva la última lectura. El entrenamiento sigue en la Mac." : "")
    watch.firstElementChild.textContent = session ? "Reanudar lectura" : "Ver sesión"
    return
  }
  observing = true
  watch.firstElementChild.textContent = "Pausar lectura"
  if(session) status("Conectando…","waiting")
  message(session ? "" : "Buscando la sesión en esta Mac…")
  poll()
})
window.addEventListener("pagehide",()=>{ if(observing) watch.click() })
