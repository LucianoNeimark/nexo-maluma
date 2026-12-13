import {esc, num, pct, icon, active} from "./report.js"
import {showReview, setupReview, setupTelemetry} from "./review.js"

const $ = selector => document.querySelector(selector)
const all = selector => [...document.querySelectorAll(selector)]
const base = "/api/product/"
let strategy
const engine = () => strategy?.engine() ?? $("#engine").value
const engineURL = () => engine() === "pipeline" ? "/api/pipeline/" : "/api/"
const labels = {idle:"Idle", training:"Training", evaluating:"Evaluating", completed:"Completed", failed:"Failed", stopped:"Stopped"}
const bytes = x => new TextEncoder().encode(JSON.stringify(x)).length
const metric = (name, value) => '<div class="split line"><span>'+esc(name)+'</span><strong>'+esc(value ?? "—")+'</strong></div>'
const fmt = (value, suffix="") => Number.isFinite(value) ? num(value, 2) + suffix : "—"
let caps = {}, main, current, selected, report, pending = false
let revision = 0, pipelinePoll = false, isOnline = false
let reviewKnown = false, fetchingReview = false, renderedReport, renderedStatus
const bindings = new Map()
const retryNotice = "Couldn’t verify the routing policy for the local copy. Retrying…"

// Remember the opaque call ID only. A different scan must not inherit this run.
function bindTask(id) {
  bindings.set(id, selected.id)
  try { sessionStorage.setItem("nexo.call."+id, selected.id) } catch { /* storage unavailable */ }
}

function belongsToSelection() {
  if(!selected || !current?.task_id) return true
  const id = current.task_id
  if(!bindings.has(id)) {
    try { bindings.set(id, sessionStorage.getItem("nexo.call."+id)) } catch { /* memory only */ }
  }
  const call = bindings.get(id)
  return call ? call === selected.id : report?.task_id !== id
}

function sameRun() {
  return !!current?.run && !!current.task_id && current.status === "completed" &&
    report?.engine === engine() && report.run === current.run && report.task_id === current.task_id
}

function announce(id, value) {
  $(id).textContent = value || ""
  $(id).hidden = !value
}

async function request(url, body) {
  if(body && bytes(body) > 8192) throw Error("The request exceeds the 8,192-byte limit.")
  const response = await fetch(url, {cache:"no-store", signal:AbortSignal.timeout(body ? 120000 : 5000),
    ...(body ? {method:"POST", headers:{"X-Nexo":"1","Content-Type":"application/json"},
               body:JSON.stringify(body)} : {})})
  const data = await response.json().catch(() => undefined)
  if(!response.ok) {
    const error = Error(typeof data?.detail === "string" ? data.detail : "The request failed.")
    error.status = response.status
    throw error
  }
  if(data === undefined || (data === null && url !== base+"evaluation")) throw TypeError("Invalid response")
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
    const networkError = error.name === "TypeError" || error.name === "TimeoutError"
    announce("#flow-alert", networkError
      ? "No response. Check your connection and the run status before trying again."
      : error.message)
    if(error.status === 409 || networkError || error.status >= 500) {
      // A POST may have succeeded even when its reply was lost. Keep controls
      // locked until the motor and the local replacement have been reconciled.
      const [state, latest] = await Promise.allSettled([
        request(engineURL()+"state"), request(base+"evaluation")
      ])
      if(state.status === "fulfilled") {
        if(engine() === "fedavg") main = state.value
        display(state.value)
      } else {
        display(null)
        disconnected()
      }
      if(latest.status === "fulfilled") accept(latest.value)
      else reviewKnown = false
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
  const sameCall = belongsToSelection()
  const valid = reviewKnown && sameRun() && sameCall
  const rollback = !!report && (!reviewKnown || report.mode !== "off")
  const status = !reviewKnown ? "unknown" : valid ? "current" : "other"
  if(renderedReport !== report || renderedStatus !== status) {
    renderedReport = report
    renderedStatus = status
    showReview(report, status)
    if((!valid && !$('[data-screen="audit"]').hidden) ||
       (!valid && !rollback && !$('[data-screen="deploy"]').hidden)) show(selected ? "train" : "source")
  }
  const multi = engine() === "pipeline"
  const count = (current?.workers || []).filter(w=>w.status!=="offline").length
  const canResume = current?.checkpoint?.resumable && caps.resume && !busy && sameCall
  $("#flow-play").disabled = !ready || busy || !selected || strategy?.blocked() || (strategy?.auto() ? !count && !caps.pipeline : multi ? !caps.pipeline : !count)
  $("#flow-play").hidden = active(current || {})
  $("#flow-stop").hidden = !active(current || {})
  $("#flow-stop").disabled = !ready
  $("#flow-resume").hidden = !canResume
  $("#flow-resume").disabled = !ready || !canResume
  $("#engine").disabled = pending || busy
  $("#engine option[value=pipeline]").disabled = !caps.pipeline
  $("#data-kind").disabled = pending || busy
  $("#validate").disabled = !ready || busy || !reviewKnown || !sameCall || !current?.task_id ||
    !current?.run || current.status !== "completed" || sameRun()
  $("#scan-submit").disabled = pending
  $("#source-kind").disabled = pending
  for(const button of all("[data-step]")) {
    button.disabled = pending || (button.dataset.step === "train" && !selected)
      || (button.dataset.step === "audit" && !valid)
      || (button.dataset.step === "deploy" && !valid && !rollback)
  }
  for(const button of all("[data-candidate], #telemetry-form button")) button.disabled = pending
  for(const button of all("#shadow, #activate, #resolve button, #rollout, #review-change"))
    button.disabled = !ready || !valid || (button.id === "activate" && !report?.passed)
  $("#rollback").disabled = pending || !rollback
}

function display(s) {
  current = s
  if(!s) { buttons(); return }
  strategy?.update(s)
  const pipeline = engine() === "pipeline"
  const workers = s.workers || [], m = s.metrics || {}, checkpoint = s.checkpoint
  const nodes = workers.map(w=>metric(w.name, w.status === "offline" ? "Offline" :
    w.status === "training" ? "Training" : w.status === "done" ? "Update received" : "Ready")).join("")
  $("#run-state").textContent = labels[s.status] || "No data"
  $("#run-state").className = "pill " + (Object.hasOwn(labels, s.status) ? s.status : "")
  const rows = [
    metric("Engine",pipeline ? "Pipeline" : "FedAvg"),
    metric("Round",fmt(s.round)+" / "+fmt(s.rounds)),
    '<progress aria-label="Training progress" max="'+esc(s.rounds || 8)+'" value="'+esc(s.round || 0)+'"></progress>',
    nodes || '<p class="muted">No nodes have checked in yet.</p>'
  ]
  if(s.run) rows.push(metric("Run",String(s.run).slice(0,12)))
  if(s.history?.length) rows.push(metric("Validation accuracy",s.history.at(-1)?.accuracy == null ? "—" : pct(s.history.at(-1).accuracy)))
  if(pipeline) {
    rows.push(metric("Environment",m.mode === "physical_macs" ? "Physical nodes (reported by the engine)" :
      m.mode === "local_processes" ? "Local processes" : "Unverified"))
    for(const t of s.stages || []) {
      rows.push(metric("Stage "+(t.index ?? "—")+" · layers "+(t.from ?? "—")+"–"+(t.to ?? "—"),
        [t.node || "—", t.status || "—", fmt(t.peak_mib," MiB")].join(" · ")))
    }
    rows.push(metric("Step", m.step),metric("Tokens per second",fmt(m.tokens_s)),
      metric("Transfer",fmt(m.transfer_bytes," B")),metric("Loss",fmt(m.loss)),
      metric("Parity",m.parity_passed == null ? "—" : m.parity_passed ? "Verified" : "Failed"))
  }
  if(checkpoint) rows.push(metric("Latest checkpoint",checkpoint.id),
    metric("Saved round",fmt(checkpoint.round)+" / "+fmt(checkpoint.rounds)),
    metric("Partitions",fmt(checkpoint.partitions)),
    metric("Resume",checkpoint.resumable ? "Available" : "Unavailable"))
  if(s.error) rows.push('<p class="run-fault">'+esc(s.error)+'</p>')
  const view = rows.join("")
  if($("#run-view").innerHTML !== view) $("#run-view").innerHTML = view
  buttons()
}

export function disconnected() {
  isOnline = false
  reviewKnown = false
  buttons()
}

async function restoreReview() {
  if(reviewKnown || fetchingReview) return
  const id = revision
  fetchingReview = true
  try {
    const latest = await request(base+"evaluation")
    if(id !== revision || !isOnline) return
    if(!selected && latest?.engine === "pipeline" && caps.pipeline && engine() !== "pipeline") {
      $("#engine").value = "pipeline"
      display(null)
      pipelineState()
    }
    accept(latest)
    if($("#flow-alert").textContent === retryNotice) announce("#flow-alert", "")
  } catch {
    if(id === revision) announce("#flow-alert", retryNotice)
  } finally { fetchingReview = false }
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
      $("#run-state").textContent = "Offline"
      $("#run-view").textContent = "The pipeline engine isn’t responding."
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
  restoreReview()
  if(!caps.pipeline && engine() === "pipeline") $("#engine").value = "fedavg"
  if(engine() === "fedavg") display(s)
  else pipelineState()
}

function candidates(result) {
  const names = {support_classification:"Support", classification:"Classification", other:"Other task"}
  const certainty = {high:"High",medium:"Medium",low:"Low"}
  $("#calls-title").textContent = "Detected API calls"
  $("#scan-meta").textContent = num(result.files)+(result.files === 1 ? " file · " : " files · ")+result.sha.slice(0,10)
  $("#scan-meta").title = result.sha
  const rows = result.candidates.map((c,i) => {
    const ready = c.task === "support_classification" && !c.dynamic
    const share = ready && caps.business
    const demo = result.kind === "sample"
    const scope = c.wrappers?.length ? c.wrappers.join(" → ")+" → " : ""
    return '<article class="call">'+
      '<div class="split"><strong>'+esc(c.provider === "openai" ? "OpenAI" : "Anthropic")+
      ' · '+esc(c.model || "Dynamic model")+'</strong><span class="pill'+(ready?" ready":"")+'">'+
      esc(names[c.task] || "Review")+'</span></div>'+
      '<code>'+esc(c.path)+':'+esc(c.line)+'</code><p>'+esc(scope+c.evidence)+'</p>'+
      '<p class="muted">Output · '+esc(c.contract)+'<br>Confidence · '+esc(certainty[c.confidence] || "Needs review")+'</p>'+
      (ready ? '<div class="call-actions">'+
          (share ? '<a class="primary" href="#comunidad" data-community-view="train" data-community-example>'+
            (demo ? 'Train with the community' : 'Try the community example')+icon("ArrowRight")+'</a>' : '')+
          '<button class="btn" data-candidate="'+i+'">'+(share ? 'Use my cluster' : 'Set up fine-tuning')+
            (share ? '' : ' '+icon("ArrowRight"))+'</button></div>'+
          (share ? '<p class="footnote">'+(demo
            ? 'Community uses three local nodes and synthetic examples. Your cluster can also train on approved files.'
            : 'Community trains a copy of the support example. Your repository and files stay on this Mac.')+'</p>' : '')
        : '<p class="footnote">Needs review. Training requires the predefined support categories.</p>')+'</article>'
  })
  $("#candidates").innerHTML = rows.join("") || '<p class="pad muted">No compatible calls found in the scanned files. Try another revision or the sample.</p>'
  $("#scan-info").textContent = (result.warnings || []).join(" ")
  for(const button of all("[data-candidate]")) button.onclick = () => {
    const candidate = result.candidates[button.dataset.candidate]
    if(selected?.id !== candidate.id) {
      for(const field of all("#cost-original, #cost-base, #cost-tuned")) field.value = ""
    }
    selected = candidate
    $("#selected-call").textContent = selected.path+":"+selected.line+" · "+selected.model+
      " · Testing on a copy of the support sample"
    $("#telemetry").value = ""
    $("#estimate-results").replaceChildren()
    $("#metrics-consent").checked = false
    show("train")
    const previous = engine()
    strategy?.select(current)
    if(previous !== engine()) $("#engine").onchange()
    else buttons()
  }
}

function sourceFields() {
  const kind = $("#source-kind").value
  const local = kind === "local"
  $("#source-fields").hidden = kind === "sample"
  $("#repo-input").required = kind !== "sample"
  $("#repo-label").textContent = local ? "Local clone path" : "Organization / repository"
  $("#repo-input").placeholder = local ? "/path/to/project" : "team/project"
  $("#repo-input").value = ""
  $("#source-info").textContent = {
    sample:"A store uses OpenAI to classify support requests. Try the sample for free without an API key.",
    github:"Choose a repository you have permission to scan. GitHub CLI reads the revision using your session and keeps credentials out of the browser.",
    local:"Enter the root folder of a clone you have permission to scan. Nexo reads the selected commit and skips uncommitted changes."
  }[kind]
}

const product = (route, payload) => request(base+route, payload)
async function dataset() {
  if($("#data-kind").value === "demo") return product("tasks/demo",{})
  const source = $("#provenance").value.trim()
  if(!source || !$("#data-consent").checked) throw Error("Enter the data source and confirm you have permission to use it.")
  const parts = ["train", "eval", "test"]
  const files = parts.map(part=>$("#upload-"+part).files[0])
  if(files.some(file=>!file || file.size > 12_000_000)) throw Error("Select all three JSONL files. Each file can be up to 12 MB.")
  const {upload_id} = await product("uploads",{authorized:true,source})
  for(const [i,split] of parts.entries()) {
    const send = rows=>product("uploads/"+upload_id+"/batch",{split,rows})
    let rows = []
    const lines = (await files[i].text()).split(/\r?\n/)
    for(const [index,line] of lines.entries()) {
      if(!line.trim()) continue
      let row
      try { row = JSON.parse(line) } catch { throw Error("Invalid JSON in "+split+" on line "+(index+1)+".") }
      if(rows.length >= 160 || bytes({split,rows:[...rows,row]}) > 8192) {
        if(!rows.length) throw Error("A row exceeds the 8,192-byte limit.")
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
  reviewKnown = true
  buttons()
}

export function setupProduct() {
  for(const button of all("[data-step]")) button.onclick = ()=>show(button.dataset.step)
  $("#source-kind").onchange = sourceFields
  $("#scan-form").onsubmit = event=>{
    event.preventDefault()
    run("Scanning the revision…",async()=>{
      const result = await product("scan",{kind:$("#source-kind").value,repo:$("#repo-input").value.trim(),
        ref:$("#ref-input").value.trim() || "HEAD"})
      if(result.planner && !strategy) {
        const {mount} = await import("./strategy.js")
        strategy = mount(product, buttons, run)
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
      $("#run-view").textContent = "Checking pipeline stages…"
      $("#run-state").textContent = "Checking"
      pipelineState()
    }
  }
  $("#flow-play").onclick = ()=>run("Validating data and starting training…",async()=>{
    const task = await dataset()
    bindTask(task.task_id)
    const body = {rounds:8,task_id:task.task_id}
    const s = strategy?.managed() ? await strategy.launch(body) : await request(engineURL()+"start",body)
    display(s)
  })
  $("#flow-stop").onclick = ()=>run("Stopping training…", async()=>display(await request(engineURL()+"stop",{})))
  $("#flow-resume").onclick = ()=>run("Resuming training…", async()=>{
    const id = current?.checkpoint?.id
    if(!id) throw Error("The engine didn’t report a checkpoint.")
    display(await request(engineURL()+"resume",{checkpoint_id:id}))
  })
  $("#validate").onclick = ()=>run("Calibrating the threshold and running the final test…",async()=>{
    const costs = {}
    for(const key of ["original","base","tuned"]) {
      const field = $("#cost-"+key)
      if(!field.validity.valid) throw Error("Check the costs you entered.")
      if(field.value) costs[key] = field.valueAsNumber
    }
    bindTask(current.task_id)
    accept(await product("evaluate",{task_id:current.task_id,engine:engine(),run:current.run,costs}))
    if(!sameRun()) throw Object.assign(Error("This evaluation belongs to a different run."), {status:409})
    show("audit")
  })
  $("#review-change").onclick = ()=>show("deploy")
  setupReview(product,run,()=>report,accept)
  setupTelemetry(product,run,()=>selected)
  window.addEventListener("hashchange",()=>{ if(location.hash === "#producto") buttons() })
}
