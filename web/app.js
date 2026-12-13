import {updateForecast} from "./forecast.js"
import {setupCommunity, updateCommunity} from "./community.js"
import {updateBoard, unavailable} from "./board.js"
import {setupProduct, updateProduct, disconnected} from "./product.js"
import { active, online, icon, esc, num, pct, overview, network, roster, plot, project } from "./report.js"

const $ = selector=>document.querySelector(selector)
const all = selector=>[...document.querySelectorAll(selector)]
const text = (selector,value)=>{ $(selector).textContent = value }
const html = (selector,value)=>{ $(selector).innerHTML = value }
for (const placeholder of all("[data-icon]")) placeholder.outerHTML = icon(placeholder.dataset.icon)

let state, series = "accuracy", lastSnapshot, latestScores, prediction
let requestVersion = 0, connected = false
const labels = {envios:"Shipping", pagos:"Payments", devoluciones:"Returns", cuenta:"Account"}
const statusLabels = {idle:"Idle", training:"Training", evaluating:"Evaluating", completed:"Completed", stopped:"Stopped", failed:"Failed"}
function navigate() {
  const page = ["#inicio","#entrenamiento","#costos","#probar","#producto","#comunidad"].includes(location.hash) ? location.hash : "#inicio"
  for (const link of all("nav a")) {
    $(link.hash).hidden = link.hash !== page
    if (link.hash === page) link.setAttribute("aria-current","page")
    else link.removeAttribute("aria-current")
  }
  // Put the active route first in reading order and keep each form mounted.
  if ($("#error").nextElementSibling !== $(page)) $("#error").after($(page))
  document.title = page === "#inicio" ? "Nexo · One model. Many nodes." : "Nexo · " + $(page+" h1").textContent
  window.scrollTo(0,0)
}
$(".skip").onclick = event => {
  event.preventDefault()
  $("#contenido").focus()
}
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
    text("#chartfoot",state.task_id ? "Evaluation uses a separate set of messages." : "40 synthetic messages reserved for evaluation")
    return
  }
  const value = row=>series==="accuracy"?pct(row.accuracy):num(row.loss,3)
  const metric = series==="accuracy"?num(last.correct,0)+" of "+num(last.total,0)+" correct":"Cross-entropy"
  html("#chartfoot",`<span>Base <strong>${value(first)}</strong></span>${icon("ArrowRight")}<span>Current <strong>${value(last)}</strong></span><span>${metric}</span>`)
}
for(const b of all("[data-series]")) b.onclick=()=>{series=b.dataset.series;graph()}

function render(s) {
  connected = true
  updateBoard(s)
  updateForecast(s,api)
  updateProduct(s)
  const canShare = !!s.capabilities?.business
  $("#community-link").hidden = $("#home-contribute").hidden = !canShare
  $("#home-engines").hidden = canShare || !s.capabilities?.product
  const status = $("#home-community-status")
  const shared = s.community
  status.hidden = !canShare || !shared
  if (shared) {
    const message = shared.status === "running" ? "Training · Round " + shared.round + " of " + shared.rounds
      : shared.status === "completed" ? "Model ready · " + shared.correct + " of " + shared.total + " correct"
      : shared.status === "stopped" ? "Training stopped" : "Training interrupted"
    status.querySelector("span").textContent = "Community · " + message
  }
  updateCommunity(s)
  s.workers ??= []
  s.history ??= []
  state=s
  s.workers.sort((a,b)=>a.name.localeCompare(b.name,"en-US"))
  const key = JSON.stringify([s.status,s.run,s.round,s.history.length,s.workers,s.mode])
  html("#overview",overview(s))
  if(key===lastSnapshot) return
  lastSnapshot=key
  warn(s.error)
  $("#connection").classList.remove("down")
  text("#mode",s.mode==="vpn"?"VPN port active":"Local mode")
  $("#configure").disabled=!active(s)&&!online(s).length
  $("#configure").classList.toggle("danger",active(s))
  html("#configure",icon(active(s)?"Square":"Play")+(active(s)?"Stop":s.available?"Train again":"Start training"))
  $("#download").hidden=!s.available
  $("#status").className="pill "+s.status
  text("#status",statusLabels[s.status])
  html("#map",network(s))
  html("#mapfoot",`<span>${icon("Workflow")}FedAvg</span><span>${icon("ArrowUpRight")}${num(s.bytes/1024,2)} KiB per update</span>`)
  html("#roster",roster(s))
  text("#nodeSummary",num(s.samples,0)+" examples · "+num(s.bytes/4,0)+" trainable parameters")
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
      updateForecast(null,api)
      disconnected()
      lastSnapshot=null
      $("#connection").classList.add("down")
      text("#mode","Offline")
      $("#configure").disabled=true
      warn("Couldn’t reach the coordinator. Make sure ./nexo.sh server is running.")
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
$("#guide").onclick=$("#help").onclick=()=>dialog("Demo guide",`
  ${state?.capabilities?.business ? `<h3>Explore Nexo</h3><p>Start in <a class="jump" href="#producto">Repository</a> to find a support classifier. In <a class="jump" data-community-view="train" href="#comunidad">Community</a>, run the example with synthetic data, download the adapter and test a reversible patch. Contributors earn demo credits for completed jobs.</p>` : ""}
  <h3>1 · Distribute training</h3><p>Each node fine-tunes Qwen with LoRA on a share of 160 synthetic messages. In local mode, all nodes run on one machine. Select “Connect node” to add a remote node.</p>
  <h3>2 · Read the chart</h3><p>After each round, the coordinator averages the updates, weighting each node by its number of examples. It measures accuracy and loss on 40 separate messages. “pp” stands for percentage points.</p>
  <h3>3 · Test the model and estimate costs</h3><p>Classify a new message. In Costs, set the threshold for sending messages to the API and check how many local predictions would be wrong.</p>
  <a class="btn primary jump" href="#probar">Test model ${icon("ArrowRight")}</a>`)
modal.addEventListener("click",e=>{if(e.target.closest(".jump")) modal.close()})
$("#board-connect").onclick=$("#join").onclick=()=>{
  const url=state?.vpn_url
  const address=url?.replace("http://","").replace(/:8766$/,"")
  dialog("Connect a node",`
    <p>Connect both machines to the same private VPN. This demo requires trusted Apple silicon Macs running macOS 14 or later.</p>
    <h3>1 · On the coordinator</h3>
    ${url?`<p>The node port is open. Share this address and the session key shown in Terminal with the new node.</p><pre>${esc(address)}</pre>`:`<p>Open <code>Nexo Coordinador.command</code> and enter the coordinator’s IPv4 address on the VPN. Use the new dashboard on port 8775. The session key appears in Terminal.</p>`}
    <h3>2 · On the remote node</h3>
    <p>Unzip the archive and open <strong>Nexo Nodo.app</strong>. Enter the coordinator’s IP address and session key, connect the node and wait until it’s ready to train.</p>
    <p>The node will join the next training run. Keep the app open and the VPN connected.</p>`)
}
$("#configure").onclick=()=>{
  if(active(state)) {
    dialog("Stop training?",`<p>This discards updates in progress. The last completed adapter stays available.</p><button class="primary danger" id="confirm">Stop training</button>`)
    $("#confirm").onclick=()=>command("stop",{})
  } else {
    dialog("New training run",`
      <p>Fine-tune Qwen2.5 0.5B on ${num(state.samples,0)} examples across ${online(state).length} active ${online(state).length===1?"node":"nodes"}. The previous adapter stays available until this run finishes.</p>
      <form id="newRun"><label for="rounds">Training rounds</label>
        <input id="rounds" name="rounds" type="number" min="1" max="12" value="8" required autocomplete="off">
        <p class="muted">Choose 1 to 12 rounds. Each round makes one pass through the training set.</p>
        <button type="submit" class="primary" id="confirm">${icon("Play")}Start training</button></form>`)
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
function routing(result){
  if(!result) return ""
  const threshold=$("#threshold").valueAsNumber
  const local=result.confidence>=threshold/100
  return '<div class="route"><strong>'+(local?"Classify locally":"Send for review")+
    '</strong> · Threshold '+threshold+'% <a href="#costos">Adjust</a></div>'
}
function showPrediction() {
  const {base, tuned} = prediction || {}
  function value(row, label) {
    const p = row?.probabilities?.[label] ?? (row?.label === label ? row.confidence : null)
    return Number.isFinite(p) && p >= 0 && p <= 1 ? p : null
  }
  const bar = p => `<span class="score-track" aria-hidden="true"><i style="width:${100*(p ?? 0)}%"></i></span>`
  const score = p => `<b>${p==null ? "—" : pct(p)}</b>`
  const breakdown = Object.entries(labels).map(([key,name])=>{
    const left = value(base,key), right = value(tuned,key)
    const top = (tuned || base)?.label === key
    return `<div class="compare-row">${score(left)}${bar(left)}<span class="category${top?" top-choice":""}">${name}</span>${bar(right)}${score(right)}</div>`
  }).join("")
  const heading = (label,row)=>label+(row ? " · "+(labels[row.label] || "—") : "")
  const message = !base ? "Classify a message to see the model scores." :
    !tuned ? 'Train a model to compare it with base Qwen.' : ""
  html("#predictions",`<div class="model-preview">
    <div class="preview-names"><span>${heading("Base",base)}</span><span>${heading("Qwen + LoRA",tuned)}</span></div>
    ${breakdown}${message ? "<p>"+message+"</p>" : ""}</div>`+
    routing(tuned)+(base ? `<div class="muted">${num(base.tokens,0)} input tokens · ${num(prediction.ms,0)} ms total</div>` : ""))
}
$("#predict").onsubmit=async e=>{
  e.preventDefault()
  const query=$("#message").value.trim()
  if(!query){$("#message").focus();text("#predictions","Enter a message to continue.");return}
  $("#test").disabled=true
  text("#test span","Classifying…")
  const start=performance.now()
  try {
    const result=await api("predict",{text:query})
    if(query===$("#message").value.trim()){
      prediction={...result,ms:performance.now()-start}
      showPrediction()
    }
  } catch(error){text("#predictions","Couldn’t classify the message. Check the coordinator.")}
  finally{$("#test").disabled=false;text("#test span","Classify message")}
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
