import {setupProduct, updateProduct, disconnected} from "./product.js"
import { active, online, icon, esc, num, pct, overview, network, roster, plot, project } from "./report.js"

const $ = selector=>document.querySelector(selector)
const all = selector=>[...document.querySelectorAll(selector)]
const text = (selector,value)=>{ $(selector).textContent = value }
const html = (selector,value)=>{ $(selector).innerHTML = value }
for (const placeholder of all("[data-icon]")) placeholder.outerHTML = icon(placeholder.dataset.icon)

let state, series = "accuracy", lastSnapshot, latestScores, prediction
let requestVersion = 0, connected = false
const labels = {envios:"Envíos", pagos:"Pagos", devoluciones:"Devoluciones", cuenta:"Cuenta"}
const statusLabels = {idle:"En espera", training:"Entrenando", evaluating:"Evaluando", completed:"Completado", stopped:"Detenido", failed:"Interrumpido"}
function navigate() {
  const page = ["#entrenamiento","#costos","#probar","#producto"].includes(location.hash) ? location.hash : "#entrenamiento"
  for (const link of all("nav a")) {
    $(link.hash).hidden = link.hash !== page
    if (link.hash === page) link.setAttribute("aria-current","page")
    else link.removeAttribute("aria-current")
  }
  document.title = "Nexo · " + $(page+" h1").textContent
  window.scrollTo(0,0)
}
setupProduct()
navigate()
window.addEventListener("hashchange", navigate)

function warn(message) {
  $("#error").hidden = !message
  text("#error",message || "")
}
async function api(route,body) {
  const response = await fetch("/api/"+route, body === undefined ? {cache:"no-store"} :
    {method:"POST",headers:{"X-Nexo":"1","Content-Type":"application/json"},body:JSON.stringify(body)})
  if(!response.ok) throw Error((await response.json()).detail || "Revisá el coordinador y volvé a intentar.")
  return response.json()
}
function graph() {
  for(const b of all("[data-series]")) b.setAttribute("aria-pressed",String(b.dataset.series===series))
  if (!state) return
  html("#chart",plot(state,series))
  const first=state.history[0], last=state.history.at(-1)
  if(!last) {
    text("#chartfoot","40 consultas sintéticas reservadas para evaluación")
    return
  }
  const value = row=>series==="accuracy"?pct(row.accuracy):num(row.loss,3)
  const metric = series==="accuracy"?last.correct+" de "+last.total+" aciertos":"Entropía cruzada"
  html("#chartfoot",`<span>Base <strong>${value(first)}</strong></span>${icon("ArrowRight")}<span>Actual <strong>${value(last)}</strong></span><span>${metric}</span>`)
}
for(const b of all("[data-series]")) b.onclick=()=>{series=b.dataset.series;graph()}

function render(s) {
  connected = true
  updateProduct(s)
  s.workers ??= []
  s.history ??= []
  state=s
  s.workers.sort((a,b)=>a.name.localeCompare(b.name))
  const key = JSON.stringify([s.status,s.run,s.round,s.history.length,s.workers,s.mode])
  html("#overview",overview(s))
  if(key===lastSnapshot) return
  lastSnapshot=key
  warn(s.error)
  $("#connection").classList.remove("down")
  text("#mode",s.mode==="vpn"?"Puerto VPN activo":"Modo local")
  $("#configure").disabled=!active(s)&&!online(s).length
  $("#configure").classList.toggle("danger",active(s))
  html("#configure",icon(active(s)?"Square":"Play")+(active(s)?"Detener":s.available?"Volver a entrenar":"Iniciar entrenamiento"))
  $("#download").hidden=!s.available
  $("#status").className="pill "+s.status
  text("#status",statusLabels[s.status])
  html("#map",network(s))
  html("#mapfoot",`<span>${icon("Workflow")}FedAvg</span><span>${icon("ArrowUpRight")}${s.bytes/1024} KiB por aporte</span>`)
  html("#roster",roster(s))
  text("#nodeSummary",s.samples+" ejemplos · "+num(s.bytes/4)+" parámetros ajustables")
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
      disconnected()
      lastSnapshot=null
      $("#connection").classList.add("down")
      text("#mode","Sin conexión")
      $("#configure").disabled=true
      warn("No se puede leer el estado del coordinador. Verificá que ./nexo.sh server esté activo.")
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
$("#guide").onclick=$("#help").onclick=()=>dialog("Guía de la demo",`
  <h3>1 · Distribuí el entrenamiento</h3><p>Cada nodo recibe una parte de las 160 consultas sintéticas y ajusta Qwen con LoRA. En el modo local todos usan la misma Mac. Para sumar equipos usá “Conectar nodo”.</p>
  <h3>2 · Mirá la curva</h3><p>Al final de cada ronda, el coordinador promedia los ajustes según la cantidad de ejemplos de cada nodo. Mide los aciertos y la pérdida en otras 40 consultas. “pp” significa puntos porcentuales.</p>
  <h3>3 · Probá el modelo y estimá el gasto</h3><p>Clasificá un mensaje nuevo. En Costos, elegí cuándo derivar a una API y revisá cuántos errores quedarían en las consultas locales.</p>
  <a class="btn primary jump" href="#probar">Probar modelo ${icon("ArrowRight")}</a>`)
modal.addEventListener("click",e=>{if(e.target.closest(".jump")) modal.close()})
$("#join").onclick=()=>{
  const url=state?.vpn_url
  const address=url?.replace("http://","").replace(/:8766$/,"")
  dialog("Conectar otra Mac",`
    <p>Conectá ambas Mac a la misma VPN privada. Usá equipos de confianza con Apple Silicon y macOS 14 o posterior.</p>
    <h3>1 · En esta Mac</h3>
    ${url?`<p>El puerto de nodos está activo. Compartí esta dirección y la clave de sesión que figura en tu terminal.</p><pre>${esc(address)}</pre>`:`<p>Abrí <code>Nexo Coordinador.command</code> e ingresá la IPv4 de esta Mac en la VPN. Usá el nuevo panel del puerto 8775. La clave aparece en la terminal.</p>`}
    <h3>2 · En la otra Mac</h3>
    <p>Abrí <strong>Nexo Nodo.app</strong> desde el ZIP descomprimido, ingresá la IP del coordinador y la clave, y elegí “Conectar nodo”. Esperá a que diga “Listo para entrenar”.</p>
    <p>El nodo se suma al próximo entrenamiento. Mantené la app abierta y la VPN conectada.</p>`)
}
$("#configure").onclick=()=>{
  if(active(state)) {
    dialog("¿Detener el entrenamiento?",`<p>Se descartan las actualizaciones en curso. El último adaptador completo queda disponible.</p><button class="primary danger" id="confirm">Detener entrenamiento</button>`)
    $("#confirm").onclick=()=>command("stop",{})
  } else {
    dialog("Nuevo entrenamiento",`
      <p>Partí de Qwen2.5 0.5B y distribuí ${state.samples} ejemplos entre los ${online(state).length} nodos activos. El último adaptador seguirá disponible hasta completar el siguiente.</p>
      <form id="newRun"><label for="rounds">Rondas de entrenamiento</label>
        <input id="rounds" name="rounds" type="number" min="1" max="12" value="8" required autocomplete="off">
        <p class="muted">De 1 a 12 rondas. Cada ronda recorre el conjunto de entrenamiento una vez.</p>
        <button type="submit" class="primary" id="confirm">${icon("Play")}Iniciar entrenamiento</button></form>`)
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
function clearPrediction(){prediction=null;showPrediction()}
$("#message").oninput=clearPrediction
function routing(result){
  if(!result) return ""
  const threshold=$("#threshold").valueAsNumber
  const local=result.confidence>=threshold/100
  return '<div class="route"><strong>'+(local?"Clasificación local":"Derivar a revisión")+
    '</strong> · Umbral del '+threshold+'% <a href="#costos">Ajustar</a></div>'
}
function showPrediction(){
  function scoreCard(title,row){
    if(!row) return `<div class="muted">Completá un entrenamiento para comparar el ajuste.</div>`
    return `<div class="score"><div class="split"><span>${title}</span><strong>${labels[row.label]} · ${pct(row.confidence)}</strong></div>
            <div class="meter"><div style="width:${row.confidence*100}%"></div></div></div>`
  }
  html("#predictions",prediction?
    scoreCard("Qwen base",prediction.base)+scoreCard("Qwen + LoRA",prediction.tuned)+routing(prediction.tuned)+
    `<div class="muted">${prediction.base.tokens} tokens de entrada · ${num(prediction.ms,0)} ms en total</div>`:
    `<div class="empty">${icon("FlaskConical")}<strong>Probá con un mensaje</strong>Elegí un ejemplo o escribí tu propia consulta.</div>`)
}
$("#predict").onsubmit=async e=>{
  e.preventDefault()
  const query=$("#message").value.trim()
  if(!query){$("#message").focus();text("#predictions","Escribí una consulta para continuar.");return}
  $("#test").disabled=true
  text("#test span","Clasificando…")
  const start=performance.now()
  try {
    const result=await api("predict",{text:query})
    if(query===$("#message").value.trim()){
      prediction={...result,ms:performance.now()-start}
      showPrediction()
    }
  } catch(error){text("#predictions","No se pudo clasificar la consulta. Revisá el coordinador.")}
  finally{$("#test").disabled=false;text("#test span","Clasificar consulta")}
}

const money=v=>"USD "+num(v,2)
function simulate() {
  text("#confidence", $("#threshold").value+"%")
  if(!latestScores){
    html("#simulation",`<div class="empty">${icon("ChartNoAxesCombined")}<strong>Faltan resultados</strong>Completá un entrenamiento para estimar el costo.</div>`)
    return
  }
  const inputs=[...$("#rates").elements].filter(el=>el.tagName==="INPUT")
  if(inputs.some(input=>!input.validity.valid)){
    text("#simulation","Revisá los valores ingresados. Usá cantidades y tarifas válidas.")
    return
  }
  const values=Object.fromEntries(inputs.map(el=>[el.name,el.valueAsNumber]))
  const p=project(latestScores,values)
  const n=latestScores.length
  const costs=[
    ["Solo API",money(p.baseCost)],["API con derivación + costo local",money(p.projected)],
    ["Tokens externos evitados",num(p.avoidedTokens,0)],
    ["Consultas locales de la muestra",p.selected+" de "+n],
    ["Errores entre las locales",p.selected-p.correct]
  ]
  html("#simulation",`<div class="result"><span>${p.net>=0?"Ahorro neto estimado":"Sobrecosto estimado"}</span><strong>${money(Math.abs(p.net))}</strong></div>
    ${costs.map(([name,value])=>`<div class="split line"><span>${name}</span><strong>${value}</strong></div>`).join("")}
    <p class="footnote">Proyección sobre ${n} consultas sintéticas con la longitud de entrada medida por Qwen y un token de salida. La API puede tokenizar distinto. Incluí energía, operación y entrenamiento en el costo local. La estimación excluye el costo de los errores.</p>`)
}
$("#rates").oninput=()=>{simulate();showPrediction()}
$("#rates").onsubmit=e=>e.preventDefault()
refresh()
