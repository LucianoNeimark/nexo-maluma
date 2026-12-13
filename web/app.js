import {roleChoices, invitation, copyMessage} from "./contribute.js"
import {updateForecast} from "./forecast.js"
import {setupCommunity, updateCommunity} from "./community.js"
import {updateBoard, unavailable} from "./board.js"
import {setupProduct, updateProduct, disconnected} from "./product.js"
import { active, online, icon, esc, num, pct, numero, porcentaje, overview, network, roster, plot, project } from "./report.js"

const $ = selector=>document.querySelector(selector)
const all = selector=>[...document.querySelectorAll(selector)]
const text = (selector,value)=>{ $(selector).textContent = value }
const html = (selector,value)=>{ $(selector).innerHTML = value }
for (const placeholder of all("[data-icon]")) placeholder.outerHTML = icon(placeholder.dataset.icon)

let state, series = "accuracy", lastSnapshot, latestScores, prediction
let requestVersion = 0, connected = false
const labels = {envios:"Envíos", pagos:"Pagos", devoluciones:"Devoluciones", cuenta:"Cuenta"}
const statusLabels = {idle:"En espera", training:"Entrenando", evaluating:"Evaluando", completed:"Completado", stopped:"Detenido", failed:"Error"}
function navigate() {
  // Following the training guide in a tab already linked to a Mac skips setup.
  if(location.hash==="#entrenar") history.replaceState(null,"","#entrenamiento")
  const screens = all("#contenido > section")
  const page = screens.some(screen=>"#"+screen.id===location.hash) ? location.hash : "#inicio"
  for(const screen of screens) screen.hidden = "#"+screen.id !== page
  const train = $('nav a[href="#entrenamiento"]')
  if (page==="#entrenamiento") train.setAttribute("aria-current","page")
  else train.removeAttribute("aria-current")
  // Put the active route first in reading order and keep each form mounted.
  if ($("#error").nextElementSibling !== $(page)) $("#error").after($(page))
  document.title = page === "#inicio" ? "Nexo · Entrenamiento distribuido" : "Nexo · " + $(page+" h1").textContent
  if (page==="#entrenamiento" && connected) updateDistribution(state)
  window.scrollTo(0,0)
}
$(".skip").onclick = event => {
  event.preventDefault()
  $("#contenido").focus()
}
html("#home-roles",roleChoices(false))
setupProduct()
setupCommunity()
navigate()
window.addEventListener("hashchange", navigate)

function warn(message) {
  $("#error").hidden = !message
  text("#error",message || "")
}
async function api(route,body) {
  const response = await fetch("/api/"+route, body === undefined ? {cache:"no-store"} :
    {method:"POST",headers:{"X-Nexo":"1","Content-Type":"application/json"},body:JSON.stringify(body)})
  if(!response.ok) throw Error((await response.json()).detail || "Check the coordinator and try again.")
  return response.json()
}
function graph() {
  for(const b of all("[data-series]")) b.setAttribute("aria-pressed",String(b.dataset.series===series))
  if (!state) return
  html("#chart",plot(state,series))
  const first=state.history[0], last=state.history.at(-1)
  if(!last) {
    text("#chartfoot",state.task_id ? "La evaluación usa mensajes separados del entrenamiento." : "Se reservan 40 mensajes para evaluar el modelo.")
    return
  }
  const value = row=>series==="accuracy"?porcentaje(row.accuracy):numero(row.loss,3)
  const metric = series==="accuracy"?num(last.correct,0)+" de "+num(last.total,0):"Entropía cruzada"
  html("#chartfoot",`<span>Base <strong>${value(first)}</strong></span>${icon("ArrowRight")}<span>Actual <strong>${value(last)}</strong></span><span>${metric}</span>`)
}
for(const b of all("[data-series]")) b.onclick=()=>{series=b.dataset.series;graph()}

// The coordinator resets per-node counts on each new round. Only accepted
// updates count here, even while another node is still working.
function updateProgress(s) {
  const done = s.workers.reduce((sum,node)=>sum+(node.samples || 0),0)
  const last = s.history.at(-1)
  const phase = {
    idle: online(s).length ? "Listo para repartir los ejemplos" : "Esperando nodos",
    training: "Ronda "+num(s.round,0)+" · "+num(done,0)+" de "+num(s.samples,0)+" ejemplos procesados",
    evaluating: s.round ? "Evaluando los ajustes de la ronda "+num(s.round,0) : "Evaluando el modelo base",
    completed: last ? numero(last.samples || s.samples,0)+" ejemplos por ronda" : "Entrenamiento completo",
    stopped: "Entrenamiento detenido", failed: "Entrenamiento interrumpido"
  }
  const progress = s.status==="training" && s.samples>0 ?
    `<progress aria-label="Ejemplos procesados" value="${Number(done)}" max="${Number(s.samples)}"></progress>` : ""
  html("#mapfoot",`<span>${phase[s.status] || ""}</span>${progress}`)
}

// A layer placement is an independent, timestamped measurement. Never use
// these links or ranges to describe the current data-parallel training run.
let nextMeasurement = 0, readingMeasurement = false
async function updateDistribution(s) {
  const card = $("#distribution")
  if (!s.capabilities?.product) { card.hidden = true; return }
  if (location.hash!=="#entrenamiento" || document.hidden || readingMeasurement ||
      performance.now()<nextMeasurement) return
  readingMeasurement = true
  nextMeasurement = performance.now()+30000
  try {
    const {measurement:m} = await api("product/distribution")
    if (!m || !connected) { card.hidden = true; return }
    if (!card.hidden && card.dataset.at===String(m.measured_at)) return
    const date = new Date(m.measured_at*1000).toLocaleString("es-AR",{dateStyle:"short",timeStyle:"short"})
    const locationLabel = m.local ? "Una Mac · "+(m.links.length+1)+" procesos" : (m.links.length+1)+" Macs"
    const layers = m.stages.at(-1).to+1
    const segments = m.stages.map(t=>`<i style="flex:${Number(t.to-t.from+1)}"></i>`).join("")
    const ranges = m.stages.map(t=>`<span><b>${esc(t.node)}</b> ${esc(t.from)}–${esc(t.to)}</span>`).join("")
    const latency = m.links.map(l=>`<span>${esc(l.from)} ↔ ${esc(l.to)} <b>${Number(l.rtt_ms).toLocaleString("es-AR",{maximumFractionDigits:3})} ms</b></span>`).join("")
    const result = !m.trained ? "Se calculó el reparto sin entrenar." :
      num(m.steps,0)+(m.steps===1?" paso de entrenamiento.":" pasos de entrenamiento.")+
      (m.parity==null ? "" : m.parity ? " El resultado coincidió exactamente con el modelo completo." : " El resultado difirió del modelo completo.")
    card.innerHTML = `<div><h2>Última prueba por capas</h2><p>${locationLabel} · ${esc(date)}</p></div>
      <div><h3>Reparto de ${num(layers,0)} capas</h3><div class="layer-bar" aria-hidden="true">${segments}</div>
      <div class="layer-key">${ranges}</div></div>
      <div><h3>Latencia de ida y vuelta</h3><div class="link-times">${latency}</div></div>
      <details><summary>Cómo se midió</summary>
      <p>En esta prueba, Nexo evaluó ${num(m.candidates,0)} repartos del modelo. ${result} El entrenamiento de arriba reparte ejemplos entre nodos.</p></details>`
    card.dataset.at=m.measured_at
    card.hidden = false
  } catch {
    card.hidden = true
  } finally {
    readingMeasurement = false
  }
}

function render(s) {
  connected = true
  updateBoard(s)
  updateForecast(s,api)
  updateProduct(s)
  updateCommunity(s)
  s.workers ??= []
  s.history ??= []
  state=s
  s.workers.sort((a,b)=>a.name.localeCompare(b.name,"en-US"))
  const key = JSON.stringify([s.status,s.run,s.round,s.history.length,s.workers,s.mode])
  html("#overview",overview(s))
  updateDistribution(s)
  if(key===lastSnapshot) return
  lastSnapshot=key
  warn(s.error)
  $("#connection").classList.remove("down")
  text("#mode",s.mode==="vpn"?"Red privada":"Modo local")
  $("#configure").disabled=!active(s)&&!online(s).length
  $("#configure").classList.toggle("danger",active(s))
  html("#configure",icon(active(s)?"Square":"Play")+(active(s)?"Detener":s.available?"Volver a entrenar":"Entrenar"))
  $("#download").hidden=$("#try-model").hidden=!s.available || active(s)
  $("#status").className="pill "+s.status
  text("#status",statusLabels[s.status])
  html("#map",network(s))
  updateProgress(s)
  updateGuests(s)
  html("#roster",roster(s))
  text("#nodeSummary",numero(s.samples,0)+" ejemplos · "+numero(s.bytes/1024,1)+" KiB por ajuste")
  graph()
  latestScores = s.available_scores?.length ? s.available_scores : undefined
  if(prediction && prediction.available_run!==s.available_run) prediction=null
  showPrediction()
  simulate()
}

async function refresh(){
  const version=requestVersion
  try {
    const s=await api("state")
    if(version===requestVersion) render(s)
  } catch(error){
    if (version===requestVersion) {
      connected=false
      unavailable()
      $("#distribution").hidden = true
      nextMeasurement = 0
      text("#mapfoot","Sin conexión con el coordinador.")
      if ($("#guest-status")) text("#guest-status","Se perdió la conexión con el coordinador.")
      updateForecast(null,api)
      disconnected()
      lastSnapshot=null
      $("#connection").classList.add("down")
      text("#mode","Sin conexión")
      $("#configure").disabled=true
      warn("Se perdió la conexión con la Mac. Comprobá que Nexo siga abierto.")
      console.error(error)
    }
  }
  setTimeout(refresh,connected&&active(state)?450:2000)
}

const modal=$("#modal")
$("#close").onclick=()=>modal.close()
modal.addEventListener("click",event=>{ if (event.target===modal) modal.close() })
function dialog(title,body){
  text("#modalTitle",title)
  html("#modalBody",body)
  modal.showModal()
}
$("#guide").onclick=$("#help").onclick=()=>dialog("Cómo funciona Nexo",`
  <h3>Entrenar</h3><p>El coordinador reparte los ejemplos entre los nodos. Cada nodo ajusta su copia de Qwen. Al terminar la ronda, el coordinador combina los ajustes y comprueba cuántas consultas clasifica bien el modelo.</p>
  <h3>Aportar</h3><p>Con una invitación del grupo, tu Mac puede encargarse de una parte del entrenamiento.</p>
  <button type="button" class="btn jump" data-contribute>Aportar mi computadora</button>`)
modal.addEventListener("click",e=>{if(e.target.closest(".jump")) modal.close()})
function updateGuests(s) {
  const label = $("#guest-status")
  if (!label) return
  const guests = online(s).filter(w=>w.local===false)
  label.classList.toggle("received",guests.length>0)
  const message = guests.length ? "En línea · "+guests.map(w=>w.name).join(", ") : "Esperando que se conecte otra Mac…"
  if (label.textContent!==message) label.textContent=message
}
$("#board-connect").onclick=$("#join").onclick=()=>{
  const group=state?.mode==="vpn"
  const address=state?.vpn_url?.replace("http://","").replace(/:8766$/,"")
  dialog("Sumar otra Mac",`
    <ol class="nexo-steps">
      <li>${group ?
        `<b>El coordinador está en modo de equipo</b><p>Conectá ambas Macs a la misma VPN privada.</p>${address?`<pre>${esc(address)}</pre>`:""}` :
        `<b>Pasá del modo local al modo de equipo</b><p>Conectá las dos Macs a la misma VPN privada. Abrí <strong>Nexo Coordinador.command</strong> en la carpeta de Nexo. Confirmá la IP de tu Mac y dejá la terminal abierta.</p>`}</li>
      <li><b>Invitá a alguien de confianza</b><p>Mandale la guía. Pasale por privado <strong>Nexo-Nodo.zip</strong>, la IP y la clave que muestra la terminal.</p></li>
      <li><b>Esperá a que aparezca su Mac</b><p>${group ? "Cuando la veas en el gráfico, ya podés entrenar." : "Usá el panel que abrió el coordinador. Cuando veas las dos Macs en el gráfico, elegí Entrenar en ese panel."}</p></li>
    </ol>
    ${group ? '<div id="guest-status" role="status"></div>' : ""}
    <button type="button" id="copy-invitation" class="primary">${icon("Copy")}Copiar invitación</button>
    <div class="copy-notice" id="share-status" role="status">El mensaje incluye la guía. La IP y la clave se pasan por separado.</div>`)
  copyMessage($("#copy-invitation"),$("#share-status"),invitation)
  if(group) updateGuests(state)
}
$("#configure").onclick=()=>{
  if(active(state)) {
    dialog("¿Detener el entrenamiento?",`<p>Se descartan los ajustes en curso. Conservás el último adaptador completo.</p><button class="primary danger" id="confirm">Detener</button>`)
    $("#confirm").onclick=()=>command("stop",{})
  } else {
    const count = online(state).length
    dialog("Entrenar mi modelo",`
      <p>Enseñale a Qwen a clasificar consultas de soporte. Para empezar, ya tenés ejemplos cargados.</p>
      <div class="task-sample"><span>“Me cobraron dos veces”</span>${icon("ArrowRight")}<b>Pagos</b></div>
      <p>${count} ${count===1?"nodo":"nodos"}${state.mode==="local"?" en esta Mac":""} · ${state.task_id?"Se usará el conjunto inicial de consultas.":num(state.samples,0)+" ejemplos por ronda."}</p>
      <form id="newRun"><label for="rounds">Rondas</label>
        <input id="rounds" name="rounds" type="number" min="1" max="12" value="8" required autocomplete="off">
        <p class="muted">Cada ronda recorre los ejemplos una vez. Al terminar, elegí <b>Probar modelo</b> y escribí otra consulta.</p>
        <button type="submit" class="primary" id="confirm">${icon("Play")}Empezar a entrenar</button></form>
        ${state.capabilities?.product ? '<a class="subtle jump" id="product-link" href="#producto">Usar mis propios datos</a>' : ""}`)
    $("#newRun").onsubmit=e=>{e.preventDefault();command("start",{rounds:$("#rounds").valueAsNumber})}
  }
}
async function command(route,payload){
  $("#confirm").disabled=true
  requestVersion++
  try {
    const s=await api(route,payload)
    requestVersion++
    render(s)
  } catch(error){warn(error.message)}
  finally{modal.close()}
}

const examples={
  pagos:$("#message").value,
  envios:"Mi paquete sigue sin llegar",
  devoluciones:"La campera me quedó grande, ¿cómo hago para cambiarla?",
  cuenta:"No recuerdo la contraseña y tampoco puedo entrar al mail."
}
for(const [key,value] of Object.entries(examples)){
  const button=document.createElement("button")
  button.type="button"
  button.textContent=labels[key]
  button.onclick=()=>{$("#message").value=value; $("#message").focus(); clearPrediction()}
  $("#examples").append(button)
}
function markExample() {
  const value = $("#message").value
  text("#char-count",value.length+" / "+$("#message").maxLength)
  for (const [index, button] of all("#examples button").entries()) {
    button.setAttribute("aria-pressed",String(Object.values(examples)[index] === value))
  }
}
function clearPrediction(){prediction=null;markExample();showPrediction()}
markExample()
$("#message").oninput=clearPrediction
function showPrediction() {
  const {base, tuned} = prediction || {}
  function value(row, label) {
    const p = row?.probabilities?.[label] ?? (row?.label === label ? row.confidence : null)
    return Number.isFinite(p) && p >= 0 && p <= 1 ? p : null
  }
  const bar = p => `<span class="score-track" aria-hidden="true"><i style="width:${100*(p ?? 0)}%"></i></span>`
  const score = p => `<b>${p==null ? "—" : porcentaje(p)}</b>`
  const breakdown = Object.entries(labels).map(([key,name])=>{
    const left = value(base,key), right = value(tuned,key)
    const top = (tuned || base)?.label === key
    return `<div class="compare-row">${score(left)}${bar(left)}<span class="category${top?" top-choice":""}">${name}</span>${bar(right)}${score(right)}</div>`
  }).join("")
  const heading = (label,row)=>label+(row ? " · "+(labels[row.label] || "—") : "")
  const message = !base ? "Clasificá un mensaje para ver el resultado." :
    !tuned ? 'Entrená un modelo para compararlo con Qwen.' : ""
  html("#predictions",`<div class="model-preview">
    <div class="preview-names"><span>${heading("Base",base)}</span><span>${heading("Qwen + LoRA",tuned)}</span></div>
    ${breakdown}${message ? "<p>"+message+"</p>" : ""}</div>`+
    (base ? `<div class="muted">${num(base.tokens,0)} tokens · ${num(prediction.ms,0)} ms en total</div>` : ""))
}
$("#predict").onsubmit=async e=>{
  e.preventDefault()
  const query=$("#message").value.trim()
  if(!query){$("#message").focus();text("#predictions","Escribí un mensaje para continuar.");return}
  $("#test").disabled=true
  text("#test span","Clasificando…")
  const start=performance.now()
  try {
    const result=await api("predict",{text:query})
    if(query===$("#message").value.trim()){
      prediction={...result,ms:performance.now()-start}
      showPrediction()
    }
  } catch(error){text("#predictions","No se pudo clasificar el mensaje. Revisá el coordinador.")}
  finally{$("#test").disabled=false;text("#test span","Clasificar")}
}

const money = new Intl.NumberFormat("en-US", {style:"currency", currency:"USD"}).format
function simulate() {
  text("#confidence", $("#threshold").value+"%")
  const inputs=[...$("#rates").elements].filter(el=>el.tagName==="INPUT")
  if(inputs.some(input=>!input.validity.valid)){
    text("#simulation","Enter valid volumes and rates.")
    return
  }
  const values=Object.fromEntries(inputs.map(el=>[el.name,el.valueAsNumber]))
  if (!latestScores?.length) {
    // This break-even price depends only on the two values entered, not on model accuracy.
    const perThousand = values.localCost / values.volume * 1000
    const unitPrice = new Intl.NumberFormat("en-US", {style:"currency",currency:"USD",maximumFractionDigits:5})
    html("#simulation", `<div class="result price-preview"><span>Local cost per 1,000 requests</span>
        <strong>${unitPrice.format(perThousand)}</strong>
        <span>At full local coverage · ${num(values.volume,0)} requests per month</span></div>
      <div class="split line"><span>Monthly local cost</span><strong>${money(values.localCost)}</strong></div>
      <div class="split line"><span>API fallback</span><strong>—</strong></div>
      <div class="split line"><span>Net savings</span><strong>—</strong></div>
      <p class="footnote">Run training to measure local coverage and estimate the remaining API cost.</p>
      <a class="btn jump-to-cluster" href="#entrenamiento">Open cluster ${icon("ArrowRight")}</a>`)
    return
  }
  const p=project(latestScores,values)
  const n=latestScores.length
  const costs=[
    ["API only",money(p.baseCost)],["Local inference + API fallback",money(p.projected)],
    ["API tokens avoided",num(p.avoidedTokens,0)],
    ["Messages handled locally",num(p.selected,0)+" of "+num(n,0)],
    ["Incorrect local predictions",num(p.selected-p.correct,0)]
  ]
  html("#simulation",`<div class="result"><span>${p.net>=0?"Estimated net savings":"Estimated extra cost"}</span><strong>${money(Math.abs(p.net))}</strong></div>
    <div class="cost-bars">
    ${[p.baseCost,p.projected].map((value,i)=>`<div class="cost-bar"><div class="split"><span>${costs[i][0]}</span><strong>${costs[i][1]}</strong></div>
      <div class="meter"><div style="width:${100*value/(Math.max(p.baseCost,p.projected)||1)}%"></div></div></div>`).join("")}</div>
    ${costs.slice(2).map(([name,value])=>`<div class="split line"><span>${name}</span><strong>${value}</strong></div>`).join("")}
    <p class="footnote">This estimate uses ${num(n,0)} evaluation messages, Qwen’s input token counts and one output token per message. The API may count tokens differently. Include electricity, operations and training in your local cost. The estimate excludes the cost of errors.</p>`)
}
$("#rates").oninput=()=>{simulate();showPrediction()}
$("#rates").onsubmit=e=>e.preventDefault()
refresh()
