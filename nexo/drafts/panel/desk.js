"use strict"
const el = id => document.getElementById(id)
const sample = [
  ["Vincular redes", "¿Cómo vinculo mi cuenta de TikTok e Instagram?"],
  ["Primeras publicaciones", "¿Cuántos días tengo que hacer warm up antes de publicar?"],
  ["Postulación a campañas", "¿Cómo me postulo a una campaña?"],
  ["Revisión de videos", "¿Cuál es el horario de revisión de videos?"],
  ["Reclamo de pago", "Me pagaron menos de lo que esperaba, ¿podés revisarlo?"]
]
const options = []
let pending = false, ready = false, selected = -1, ticket = 0, training = false, lastSplit = null
function showStatus(label, tone=""){
  el("status").textContent = label
  el("status").className = "badge "+tone
}
function hint(text){
  el("hint").textContent = text
  el("hint").hidden = !text
}
function buttons(){
  el("model").disabled = pending || training
  el("train").disabled = pending || training || !ready
  el("generate").disabled = pending || training || !ready || !el("message").value.trim()
  el("generate").querySelector("span").textContent = pending ? "Generando…" : "Generar borrador"
}
function reset(){
  ticket++
  el("answer").textContent = el("latency").textContent = ""
  el("source").open = false
  el("excerpt").textContent = el("article").textContent = ""
  for(const id of ["answer","source","usage"]) el(id).hidden = true
  el("outputTitle").textContent = "Borrador de Nexo"
  hint(training ? "La generación se habilita al terminar el ajuste." : ready ? "Generá una respuesta para revisarla acá." : "Preparando el modelo local…")
  showStatus("Demo")
  el("topic").textContent = selected < 0 ? "Nueva consulta" : sample[selected][0]
  options.forEach((b,i)=>b.setAttribute("aria-pressed", String(selected === i)))
  buttons()
}
function choose(i){
  selected = i
  el("message").value = i < 0 ? "" : sample[i][1]
  reset()
  if(i < 0) el("message").focus()
}
for(const [i, [title, text]] of sample.entries()){
  const button = document.createElement("button")
  button.type = "button"
  button.className = "item"
  const label = document.createElement("strong")
  label.textContent = title
  const subtitle = document.createElement("span")
  subtitle.textContent = text
  button.append(label, subtitle)
  button.onclick = ()=>choose(i)
  options.push(button)
  el("examples").append(button)
}
el("new").onclick = ()=>choose(-1)
el("message").oninput = ()=>{ selected = -1; reset() }
el("model").onchange = reset
el("question").onsubmit = async e=>{
  e.preventDefault()
  if(pending || training || !ready || !el("message").value.trim()) return
  pending = true
  reset()
  const version = ticket
  showStatus("Procesando")
  hint("Buscando en las guías y preparando una respuesta local…")
  try{
    const response = await fetch("/api/drafts/reply", {method:"POST",cache:"no-store",
      headers:{"X-Nexo":"1","Content-Type":"application/json"},
      body:JSON.stringify({text:el("message").value.trim(), variant:el("model").value}),
      signal:AbortSignal.timeout(90000)})
    const data = await response.json()
    if(version!==ticket) return
    if(!response.ok) throw Error(typeof data.detail==="string" ? data.detail : "No se pudo generar el borrador.")
    const {result, audit} = data
    const reply = result.accion === "reply"
    const handoff = result.accion === "handoff"
    el("latency").textContent = audit.total_ms >= 1000 ? (audit.total_ms/1000).toLocaleString("es-AR",{maximumFractionDigits:2})+" s" : audit.total_ms+" ms"
    el("calls").textContent = audit.external_calls
    showStatus(reply ? "Para revisar" : handoff ? "Revisión humana" : "Sin respuesta",reply?"ok":"hold")
    if(reply){
      hint("")
      el("answer").textContent = result.respuesta
      el("answer").hidden = false
    }else{
      el("outputTitle").textContent = handoff ? "Consultar al equipo" : "No hace falta responder"
      hint(audit.reason)
    }
    if(audit.article){
      el("article").textContent = audit.article
      el("excerpt").textContent = data.excerpt || "No hay un fragmento disponible."
      el("source").hidden = false
    }
    if(audit.model){
      el("usage").textContent = ({base:"Base",lora:"LoRA",split:"LoRA por capas"})[audit.variant]+" · "+audit.input_tokens+" tokens de entrada · "+audit.output_tokens+" de salida"
      el("usage").hidden = false
    }
  }catch(error){
    if(ticket!==version) return
    showStatus("Pendiente","hold")
    hint(error.name==="Error" ? error.message : "No se recibió respuesta. Revisá la conexión con el panel local.")
  }finally{
    pending=false
    buttons()
  }
}
function displayTraining(t){
  training = ["preparing","prefix","training"].includes(t.status)
  const stored = t.status==="idle" && lastSplit
  const current = stored ? lastSplit.split_mode : t.mode
  const labels = {physical_macs:"3 Mac",physical_pair:"2 Mac",local_processes:"3 procesos locales"}
  const mode = current==="local_private"
    ? (labels[lastSplit.parent_mode] || "por capas")+" + ajuste privado"
    : labels[current] || (t.vpn_enabled ? (t.remote_stages || []).length+" de 2 etapas remotas" : "local")
  const complete = t.status==="completed"
  const label = {preparing:"Preparando",prefix:"Procesando guías",training:"Ajustando",failed:"Falló el ajuste",idle:stored?"Listo":"Sin entrenar",completed:"Listo"}
  el("runStatus").textContent = label[t.status]+" · "+mode+(complete?" · "+(t.elapsed_ms/1000).toFixed(1)+" s":"")
  function bar(id,value,max){
    el(id).max = max || 1
    el(id).value = stored ? 1 : value || 0
    el(id+"Count").textContent = stored ? "✓" : max ? (value||0)+"/"+max : ""
  }
  bar("first",t.prefix_0,t.total)
  bar("second",t.prefix_1,t.total)
  bar("last",t.step,t.steps)
  buttons()
}
let timer, lastRun
function later(fn,ms){
  clearTimeout(timer)
  timer=setTimeout(fn,ms)
}
async function watch(){
  try{
    const r=await fetch("/api/drafts/training",{cache:"no-store"})
    if(!r.ok) throw Error()
    const t=await r.json()
    const marker=JSON.stringify([t.status,t.mode,t.elapsed_ms,t.error,t.remote_stages])
    const wasTraining=training
    displayTraining(t)
    if(wasTraining!==training) buttons()
    if(training){
      el("pipeline").hidden=false
      later(watch,850)
    }else if(lastRun!==marker || !ready){
      await init(t)
    }else if(t.vpn_enabled) later(watch,2500)
    lastRun=marker
  }catch{
    el("runStatus").textContent="Reconectando…"
    later(watch,3000)
  }
}
el("train").onclick=async ()=>{
  if(training || pending || !ready) return
  training=true
  reset()
  el("runStatus").textContent="Preparando · 3 procesos locales"
  try{
    const r=await fetch("/api/drafts/train",{method:"POST",headers:{"X-Nexo":"1","Content-Type":"application/json"},
      body:JSON.stringify({mode:"local_processes",steps:20})})
    if(!r.ok){
      training=false
      buttons()
      el("runStatus").textContent=r.status===409?"Mac ocupada · volvé a intentar":"No se pudo iniciar el ajuste"
      return
    }
  }catch{
    el("runStatus").textContent="Comprobando estado…"
  }
  await watch()
}
async function init(t){
  try{
    const r = await fetch("/api/drafts/status",{cache:"no-store"})
    const s = await r.json()
    if(!r.ok) throw Error()
    ready = s.ready
    el("brand").textContent = s.brand ? s.brand.toUpperCase()+"  /  " : ""
    el("faq").textContent = s.articles+" guías · "+s.source.slice(0,8)
    el("original").textContent = s.original || "Sin configurar"
    lastSplit=s.split?s:null
    el("pipeline").hidden=!s.prepared && !s.split
    el("train").hidden=!!s.read_only
    displayTraining(t)
    el("training").textContent = s.split_mode==="local_private"
      ? (s.parent_steps ? s.parent_steps+" + " : "")+s.split_steps+" pasos · privado"
      : s.split ? s.split_examples+" ejemplos · "+s.split_steps+" pasos" : s.tuned ? s.examples+" ejemplos · "+s.steps+" pasos" : "Modelo base"
    el("model").querySelector('[value="lora"]').disabled = !s.tuned
    el("model").querySelector('[value="split"]').disabled = !s.split
    el("model").value = s.split?"split":s.tuned?"lora":"base"
    if(!ready){
      hint("El modelo todavía no está disponible. Se volverá a comprobar en unos segundos.")
      later(watch,6000)
    }else{
      reset()
      if(t.status==="failed") hint("No se pudo completar el ajuste. Revisá los pesos y los ejemplos. La versión anterior se conserva.")
      if(t.vpn_enabled) later(watch,2500)
    }
  }catch{
    ready=false
    el("faq").textContent = "Pendiente"
    hint("El coordinador está ocupado o falta la fuente local. Volvemos a intentar en unos segundos.")
    later(watch,6000)
  }
}
choose(0)
watch()
