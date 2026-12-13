import {esc, num, pct, icon, active} from "./report.js"
import {showReview, setupReview, setupTelemetry} from "./review.js"

const $ = selector => document.querySelector(selector)
const all = selector => [...document.querySelectorAll(selector)]
const base = "/api/product/"
let strategy
const engine = () => strategy?.engine() ?? $("#engine").value
const engineURL = () => engine() === "pipeline" ? "/api/pipeline/" : "/api/"
const labels = {idle:"En espera", training:"Entrenando", evaluating:"Evaluando", completed:"Completado", failed:"Interrumpido", stopped:"Detenido"}
const bytes = x => new TextEncoder().encode(JSON.stringify(x)).length
const metric = (name, value) => '<div class="split line"><span>'+esc(name)+'</span><strong>'+esc(value ?? "—")+'</strong></div>'
const fmt = (value, suffix="") => Number.isFinite(value) ? num(value, 2) + suffix : "—"
let caps = {}, main, current, selected, report, pending = false
let revision = 0, pipelinePoll = false, isOnline = false

function announce(id, value) {
  $(id).textContent = value || ""
  $(id).hidden = !value
}

async function request(url, body) {
  if(body && bytes(body) > 8192) throw Error("El pedido supera 8192 bytes.")
  const response = await fetch(url, {cache:"no-store", signal:AbortSignal.timeout(120000),
    ...(body ? {method:"POST", headers:{"X-Nexo":"1","Content-Type":"application/json"},
               body:JSON.stringify(body)} : {})})
  const data = await response.json().catch(() => null)
  if(!response.ok) {
    const error = Error(typeof data?.detail === "string" ? data.detail : "El pedido no se pudo completar.")
    error.status = response.status
    throw error
  }
  return data
}

function show(step) {
  for(const panel of all("[data-screen]")) panel.hidden = panel.dataset.screen !== step
  for(const button of all("[data-step]")) {
    if(button.dataset.step === step) button.setAttribute("aria-current","step")
    else button.removeAttribute("aria-current")
  }
  window.scrollTo(0,0)
}

async function run(message, action) {
  if(pending) return
  pending = true
  ++revision
  announce("#flow-alert", "")
  announce("#flow-notice", message)
  buttons()
  try {
    await action()
  } catch(error) {
    announce("#flow-alert", error.name === "TypeError" || error.name === "TimeoutError"
      ? "No hubo respuesta. Revisá la conexión y el estado de la corrida antes de reintentar."
      : error.message)
    if(error.status === 409) {
      try { display(await request(engineURL()+"state")) } catch { disconnected() }
    }
  } finally {
    pending = false
    announce("#flow-notice", "")
    buttons()
  }
}

function buttons() {
  const busy = active(current || {}) || active(main || {})
  const ready = isOnline && !!current && !pending
  const multi = engine() === "pipeline"
  const count = (current?.workers || []).filter(w=>w.status!=="offline").length
  const canResume = current?.checkpoint?.resumable && caps.resume && !busy
  $("#flow-play").disabled = !ready || busy || !selected || (strategy?.auto() ? !count && !caps.pipeline : multi ? !caps.pipeline : !count)
  $("#flow-play").hidden = active(current || {})
  $("#flow-stop").hidden = !active(current || {})
  $("#flow-stop").disabled = !ready
  $("#flow-resume").hidden = !canResume
  $("#flow-resume").disabled = !ready || !canResume
  $("#engine").disabled = pending || busy
  $("#engine option[value=pipeline]").disabled = !caps.pipeline
  $("#data-kind").disabled = pending || busy
  $("#validate").disabled = !ready || busy || !current?.task_id ||
    !current?.run || current.status !== "completed" || report?.run === current.run
  $("#scan-submit").disabled = pending
  $("#source-kind").disabled = pending
  for(const button of all("[data-step]")) {
    button.disabled = pending || (button.dataset.step === "train" && !selected)
      || (["audit","deploy"].includes(button.dataset.step) && !report)
  }
  for(const button of all("[data-candidate], #shadow, #rollback, #activate, #resolve button, #telemetry-form button")) {
    button.disabled = pending || (button.id === "activate" && !report?.passed)
  }
}

function display(s) {
  current = s
  if(!s) { buttons(); return }
  strategy?.update(s)
  const pipeline = engine() === "pipeline"
  const workers = s.workers || [], m = s.metrics || {}, checkpoint = s.checkpoint
  const nodes = workers.map(w=>metric(w.name, w.status === "offline" ? "Sin conexión" :
    w.status === "training" ? "Entrenando" : w.status === "done" ? "Aporte recibido" : "Listo")).join("")
  $("#run-state").textContent = labels[s.status] || "Sin datos"
  $("#run-state").className = "pill " + (Object.hasOwn(labels, s.status) ? s.status : "")
  const rows = [
    metric("Motor",pipeline ? "Por capas" : "FedAvg"),
    metric("Ronda",fmt(s.round)+" / "+fmt(s.rounds)),
    '<progress max="'+esc(s.rounds || 8)+'" value="'+esc(s.round || 0)+'"></progress>',
    nodes || '<p class="muted">Todavía no se informaron nodos.</p>'
  ]
  if(s.run) rows.push(metric("Corrida",String(s.run).slice(0,12)))
  if(s.history?.length) rows.push(metric("Exactitud en validación",s.history.at(-1)?.accuracy == null ? "—" : pct(s.history.at(-1).accuracy)))
  if(pipeline) {
    rows.push(metric("Entorno",m.mode === "physical_macs" ? "Mac físicas según el motor" :
      m.mode === "local_processes" ? "Procesos locales" : "Sin verificar"))
    for(const t of s.stages || []) {
      rows.push(metric("Etapa "+(t.index ?? "—")+" · capas "+(t.from ?? "—")+"–"+(t.to ?? "—"),
        [t.node || "—", t.status || "—", fmt(t.peak_mib," MiB")].join(" · ")))
    }
    rows.push(metric("Paso", m.step),metric("Tokens por segundo",fmt(m.tokens_s)),
      metric("Transferencia",fmt(m.transfer_bytes," B")),metric("Pérdida",fmt(m.loss)),
      metric("Paridad",m.parity_passed == null ? "—" : m.parity_passed ? "Verificada" : "Falló"))
  }
  if(checkpoint) rows.push(metric("Último checkpoint",checkpoint.id),
    metric("Ronda guardada",fmt(checkpoint.round)+" / "+fmt(checkpoint.rounds)),
    metric("Particiones",fmt(checkpoint.partitions)),
    metric("Reanudación",checkpoint.resumable ? "Disponible" : "No disponible"))
  if(s.error) rows.push('<p class="run-fault">'+esc(s.error)+'</p>')
  const view = rows.join("")
  if($("#run-view").innerHTML !== view) $("#run-view").innerHTML = view
  buttons()
}

export function disconnected() {
  isOnline = false
  buttons()
}

async function pipelineState() {
  if(pipelinePoll || pending || !caps.pipeline || engine() !== "pipeline") return
  const id = revision
  pipelinePoll = true
  try {
    const s = await request("/api/pipeline/state")
    if(id === revision && isOnline) display(s)
  } catch {
    if(id === revision) {
      display(null)
      $("#run-state").textContent = "Sin conexión"
      $("#run-view").textContent = "No hay respuesta del motor por capas."
    }
  } finally { pipelinePoll = false }
}

export function updateProduct(s) {
  main = s
  isOnline = true
  caps = s.capabilities || {}
  $("#product-link").hidden = !caps.product
  $("#product-legacy").hidden = !!caps.product
  $("#flow").hidden = !caps.product
  if(!caps.product || pending) return
  if(!caps.pipeline && engine() === "pipeline") $("#engine").value = "fedavg"
  if(engine() === "fedavg") display(s)
  else pipelineState()
}

function candidates(result) {
  const names = {support_classification:"Soporte", classification:"Clasificación", other:"Otra tarea"}
  const certainty = {high:"Alta",medium:"Media",low:"Baja"}
  $("#calls-title").textContent = "Llamadas detectadas"
  $("#scan-meta").textContent = result.files+(result.files === 1 ? " archivo · " : " archivos · ")+result.sha.slice(0,10)
  $("#scan-meta").title = result.sha
  const rows = result.candidates.map((c,i) => {
    const ready = c.task === "support_classification" && !c.dynamic
    const scope = c.wrappers?.length ? c.wrappers.join(" → ")+" → " : ""
    return '<article class="call">'+
      '<div class="split"><strong>'+esc(c.provider === "openai" ? "OpenAI" : "Anthropic")+
      ' · '+esc(c.model || "Modelo dinámico")+'</strong><span class="pill'+(ready?" ready":"")+'">'+
      esc(names[c.task] || "Revisar")+'</span></div>'+
      '<code>'+esc(c.path)+':'+esc(c.line)+'</code><p>'+esc(scope+c.evidence)+'</p>'+
      '<p class="muted">Salida · '+esc(c.contract)+'<br>Certeza · '+esc(certainty[c.confidence] || "Por revisar")+'</p>'+
      (ready ? '<button class="btn" data-candidate="'+i+'">Preparar ajuste '+icon("ArrowRight")+'</button>'
        : '<p class="footnote">Requiere revisión. Solo se entrena el contrato fijo de soporte.</p>')+'</article>'
  })
  $("#candidates").innerHTML = rows.join("") || '<p class="pad muted">No encontramos llamadas compatibles en los archivos leídos. Probá otra revisión o el ejemplo.</p>'
  $("#scan-info").textContent = (result.warnings || []).join(" ")
  for(const button of all("[data-candidate]")) button.onclick = () => {
    selected = result.candidates[button.dataset.candidate]
    $("#selected-call").textContent = selected.path+":"+selected.line+" · "+selected.model+
      " · Prueba en una copia del ejemplo de soporte"
    $("#telemetry").value = ""
    $("#estimate-results").replaceChildren()
    $("#metrics-consent").checked = false
    show("train")
    strategy?.select(current)
    buttons()
  }
}

function sourceFields() {
  const kind = $("#source-kind").value
  const local = kind === "local"
  $("#source-fields").hidden = kind === "sample"
  $("#repo-input").required = kind !== "sample"
  $("#repo-label").textContent = local ? "Ruta del clon local" : "Organización / repositorio"
  $("#repo-input").placeholder = local ? "/ruta/al/proyecto" : "equipo/proyecto"
  $("#repo-input").value = ""
  $("#source-info").textContent = {
    sample:"Una tienda clasifica consultas con una llamada a OpenAI. Probala sin claves ni cargos.",
    github:"Usá un repo autorizado. GitHub CLI lee una revisión con tu sesión, sin pasar credenciales al navegador.",
    local:"Ingresá la carpeta raíz de un clon autorizado. Se analiza el commit indicado y se omiten cambios sin confirmar."
  }[kind]
}

const product = (route, payload) => request(base+route, payload)
async function dataset() {
  if($("#data-kind").value === "demo") return product("tasks/demo",{})
  const source = $("#provenance").value.trim()
  if(!source || !$("#data-consent").checked) throw Error("Indicá el origen y confirmá el permiso para los datos.")
  const parts = ["train", "eval", "test"]
  const files = parts.map(part=>$("#upload-"+part).files[0])
  if(files.some(file=>!file || file.size > 12_000_000)) throw Error("Seleccioná los tres JSONL, de hasta 12 MB cada uno.")
  const {upload_id} = await product("uploads",{authorized:true,source})
  for(const [i,split] of parts.entries()) {
    const send = rows=>product("uploads/"+upload_id+"/batch",{split,rows})
    let rows = []
    const lines = (await files[i].text()).split(/\r?\n/)
    for(const [index,line] of lines.entries()) {
      if(!line.trim()) continue
      let row
      try { row = JSON.parse(line) } catch { throw Error("JSON inválido en "+split+", línea "+(index+1)+".") }
      if(rows.length >= 160 || bytes({split,rows:[...rows,row]}) > 8192) {
        if(!rows.length) throw Error("Una fila excede el límite de 8192 bytes.")
        await send(rows)
        rows = []
      }
      rows.push(row)
    }
    if(rows.length) await send(rows)
  }
  return product("uploads/"+upload_id+"/finish",{})
}

function accept(reportData) {
  report = reportData
  showReview(report)
  buttons()
}

export function setupProduct() {
  for(const button of all("[data-step]")) button.onclick = ()=>show(button.dataset.step)
  $("#source-kind").onchange = sourceFields
  $("#scan-form").onsubmit = event=>{
    event.preventDefault()
    run("Analizando la revisión…",async()=>{
      const result = await product("scan",{kind:$("#source-kind").value,repo:$("#repo-input").value.trim(),
        ref:$("#ref-input").value.trim() || "HEAD"})
      if(result.planner && !strategy) {
        const {mount} = await import("./strategy.js")
        strategy = mount(product)
      }
      candidates(result)
    })
  }
  $("#data-kind").onchange = ()=>{
    $("#upload-fields").hidden = $("#data-kind").value !== "upload"
    strategy?.update(current,true)
  }
  $("#engine").onchange = ()=>{
    revision++
    strategy?.update(current,true)
    display(engine() === "fedavg" ? main : null)
    if(engine() === "pipeline") {
      $("#run-view").textContent = "Consultando las etapas…"
      $("#run-state").textContent = "Consultando"
      pipelineState()
    }
  }
  $("#flow-play").onclick = ()=>run("Validando datos e iniciando…",async()=>{
    const task = await dataset()
    const body = {rounds:8,task_id:task.task_id}
    const s = strategy?.auto() ? await strategy.launch(body) : await request(engineURL()+"start",body)
    display(s)
  })
  $("#flow-stop").onclick = ()=>run("Deteniendo…", async()=>display(await request(engineURL()+"stop",{})))
  $("#flow-resume").onclick = ()=>run("Retomando…", async()=>{
    const id = current?.checkpoint?.id
    if(!id) throw Error("El motor no informó un checkpoint.")
    display(await request(engineURL()+"resume",{checkpoint_id:id}))
  })
  $("#validate").onclick = ()=>run("Calibrando y verificando con la prueba final…",async()=>{
    const costs = {}
    for(const key of ["original","base","tuned"]) {
      const field = $("#cost-"+key)
      if(!field.validity.valid) throw Error("Revisá los costos informados.")
      if(field.value) costs[key] = field.valueAsNumber
    }
    accept(await product("evaluate",{task_id:current.task_id,engine:engine(),run:current.run,costs}))
    show("audit")
  })
  $("#review-change").onclick = ()=>show("deploy")
  setupReview(product,run,()=>report,accept)
  setupTelemetry(product,run,()=>selected)
  window.addEventListener("hashchange",()=>{ if(location.hash === "#producto") buttons() })
}
