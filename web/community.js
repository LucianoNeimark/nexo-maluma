import {active, esc, icon, num, pct} from "./report.js"

const base = "/red/api/"
const el = id => document.getElementById("community-" + id)
const modes = {
  community: ["Community", "Cpu", "Split verified training examples across three participants and combine their updates."],
  private: ["Private team", "ShieldCheck", "Your team receives the examples and keeps the trained model."],
  federated: ["Federated", "Network", "Each partner keeps its text and sends model updates to the coordinator."],
}
const labels = {envios:"Shipping", pagos:"Payments", devoluciones:"Returns", cuenta:"Account"}
const statuses = {running:"Training", completed:"Complete", failed:"Failed", stopped:"Stopped"}
const slot = n => n === 1 ? "1 round" : n + " rounds"
const visible = () => enabled && location.hash === "#comunidad"
const radios = () => document.querySelectorAll("#comunidad [name=community-mode]")
const running = () => state?.active
const findRun = () => running() || state?.runs.find(r => r.id === selection)
const notice = (id, message) => {
  el(id).textContent = message
  el(id).hidden = !message
}
const replace = (id, html) => {
  const element = el(id)
  if (element._lastHtml !== html) {
    element.innerHTML = html
    element._lastHtml = html
  }
}

let state, enabled, timer, requestId = 0
let fromExample = false
let mode = "community", selection = null
let online = false, pending = false, testing = false, clusterBusy = false
let actionError = ""

function markup() {
  return `
    <div class="intro">
      <div><h1>Team training</h1><p>Train a support classifier and compare it with the base model.</p></div>
      <button class="btn" id="community-contribute" data-contribute>${icon("Cpu")}Aportar mi computadora</button>
    </div>
    <p id="community-loading" role="status">Connecting to the coordinator…</p>
    <div id="community-workspace" hidden>
      <div class="cm-demo"><span>${icon("Workflow")}Tienda Sur · Support classifier demo</span><a class="subtle" href="#producto">Scan a repository ${icon("ArrowRight")}</a></div>
      <div id="community-training">
        <div class="cm-grid">
          <form class="panel cm-settings" id="community-form">
            <fieldset id="community-controls">
              <legend>Training network</legend>
              ${Object.entries(modes).map(([id,[title,symbol,info]]) => `
                <label class="cm-option">${icon(symbol)}<span><b>${title}</b><small>${info}</small></span>
                <input type="radio" name="community-mode" value="${id}" aria-label="${title}"></label>`).join("")}
              <div class="cm-controls">
                <label>Rounds<input id="community-rounds" type="number" min="1" max="12" step="1" value="8" required></label>
              </div>
            </fieldset>
            <p id="community-error" role="alert" hidden></p>
            <button type="submit" class="primary" id="community-start">${icon("Play")}Start training</button>
            <button type="button" class="primary danger" id="community-stop" hidden>${icon("Square")}Stop training</button>
          </form>
          <section class="panel cm-monitor" aria-labelledby="community-title">
            <div class="phead">
              <div><h2 id="community-title">Support classifier</h2><small id="community-source"></small></div>
              <span id="community-status" class="pill" role="status"></span>
            </div>
            <div class="cm-map">
              <div class="cm-model">
                <div class="cm-layers" aria-hidden="true"><i></i><i></i><i></i>${icon("BrainCircuit")}</div>
                <b>Qwen2.5</b><small>0.5B · LoRA</small>
              </div>
              <svg class="cm-links" aria-hidden="true" viewBox="0 0 120 150" preserveAspectRatio="none">
                <path d="M0 75H34Q52 75 52 57V18Q52 0 70 0H120"/>
                <path d="M0 75H120"/>
                <path d="M0 75H34Q52 75 52 93V132Q52 150 70 150H120"/>
              </svg>
              <div class="cm-nodes" id="community-nodes"></div>
            </div>
            <div class="cm-data">
              <span>${icon("Laptop")}3 nodes on one Mac</span>
              <span>${icon("Database")}160 synthetic messages</span>
            </div>
            <div class="cm-progress">
              <div class="split"><b id="community-progress"></b><small id="community-time"></small></div>
              <div id="community-ticks" aria-hidden="true"></div>
              <div class="cm-metrics">
                <div>Base model<strong id="community-base">—</strong></div>
                <div>Fine-tuned<strong id="community-score">—</strong></div>
                <div>Change<strong id="community-change">—</strong></div>
              </div>
              <small id="community-evaluation"></small>
            </div>
          </section>
        </div>
        <section class="panel cm-results" id="community-results" hidden>
          <div class="phead"><h2>Run history</h2>
            <select id="community-history" aria-label="Choose a training run"></select>
          </div>
          <p id="community-outcome" hidden></p>
          <div class="cm-test" id="community-outputs" hidden>
            <form id="community-predict">
              <label for="community-message">Test a synthetic message in Spanish</label>
              <textarea required id="community-message" rows="2" maxlength="300">Me cobraron dos veces el mismo pedido. ¿Pueden revisar el cargo?</textarea>
              <button class="btn" id="community-compare">${icon("FlaskConical")}Compare predictions</button>
              <p role="status" id="community-prediction" hidden></p>
            </form>
            <div class="cm-files">
              <h3>Integrate the model</h3>
              <p>The patch targets the sample support.py. Review it before setting NEXO_LOCAL=1. Errors or scores below 90% send the message to the original provider.</p>
              ${[["patch","Code patch"],["adapter","LoRA adapter"],["report","Training report"]].map(([id,title]) =>
                `<a id="community-${id}" download>${icon("Download")}${title}</a>`).join("")}
            </div>
          </div>
        </section>
      </div>
    </div>`
}

function select(run) {
  if (selection !== run?.id) notice("prediction", "")
  selection = run?.id || null
  if (run) {
    mode = run.mode
    el("rounds").value = run.rounds
  }
}

function apply(next) {
  const first = !state
  const previous = running()
  state = next
  online = true
  el("loading").hidden = true
  el("workspace").hidden = false
  if (running()) select(running())
  else if (previous) select(state.runs.find(r => r.id === previous.id))
  else if (fromExample) {
    mode = "community"
    select(null)
    el("rounds").value = 8
  } else if (first) select(state.runs.find(r => r.mode === mode))
  fromExample = false
  el("source").textContent = next.repo.name + " · " + next.repo.file + ":" + next.repo.line
  render()
}

function drawNetwork(run, rounds) {
  const status = run?.status
  const steps = run?.rounds ?? rounds
  const baseScore = run?.history[0]
  const last = run?.history.length > 1 ? run.history.at(-1) : null
  const done = last?.round || 0
  const nodes = run?.nodes ?? ["Tienda Sur","Casa Río","Punto Norte"].map(name => ({name}))
  replace("nodes", nodes.map((node,i) => {
    const title = mode === "community" ? "Node " + (i+1)
      : mode === "private" ? "Team " + (i+1) : node.name
    const updated = status === "running" && run.round && node.round === run.round
    let detail = (node.samples ?? [54,53,53][i]) + " examples"
    if (status === "running") detail = updated ? "Update received" : node.round ? "Round "+node.round+" done" : "Preparing"
    return `<div class="cm-node${updated ? ' cm-updated' : ''}">${icon(updated ? "CheckCircle2" : "Laptop")}
      <div><b>${esc(title)}</b><small>${esc(detail)}</small></div></div>`
  }).join(""))
  el("nodes").parentElement.classList.toggle("cm-running", status === "running")
  el("status").textContent = statuses[status] || "Ready"
  el("status").className = "pill " + (status === "running" ? "training" : status || "")
  el("progress").textContent = run ? `Round ${run.round} of ${steps}` : slot(steps) + " planned"
  el("time").textContent = run ? num(run.seconds) + " s" : "Not started"
  replace("ticks", Array.from({length:steps}, (_,i) => `<i class="${i < done ? "cm-done" : i === done && running() ? "cm-current" : ""}"></i>`).join(""))
  const score = s => s ? s.correct + " / " + s.total : "—"
  el("base").textContent = score(baseScore)
  el("score").textContent = score(last)
  const delta = last && last.correct - baseScore.correct
  el("change").textContent = last ? (delta > 0 ? "+" : "") + delta : "—"
  el("change").classList.toggle("cm-gain", delta > 0)
  el("evaluation").textContent = "Correct predictions on 40 separate messages." + (last ? " Evaluated after round "+done+"." : "")
}

function drawResults(run) {
  const runs = running() ? [running(), ...state.runs] : state.runs
  el("results").hidden = !runs.length
  if (!runs.length) return
  replace("history", '<option disabled value="">Choose a previous run</option>' + runs.map(r =>
    `<option value="${esc(r.id)}">${modes[r.mode][0]} · ${slot(r.rounds)} · ${statuses[r.status]} · ${esc(r.id.slice(0,6))}</option>`
  ).join(""))
  el("history").disabled = pending || !!running()
  el("history").value = selection || ""
  el("outputs").hidden = run?.status !== "completed"
  if (!run) return notice("outcome", "")
  if (run.status !== "completed") {
    return notice("outcome", run.status === "running" ? "Results and downloads appear when training finishes."
      : run.status === "stopped" ? "Training stopped." : "Run failed. Check the coordinator and try again.")
  }
  const last = run.history.at(-1)
  notice("outcome", (Number.isInteger(last?.over_threshold)
    ? `At a 90% threshold, ${last.over_threshold} of ${last.total} messages would stay local, including ${last.wrong_over_threshold} incorrect predictions.` : ""))
  el("compare").disabled = pending || testing || !online
  for (const file of ["patch","adapter","report"]) el(file).href = base + "runs/" + encodeURIComponent(run.id) + "/" + file
}

function render() {
  if (!state) return
  const locked = !!running() || pending || !online || clusterBusy
  const rounds = el("rounds").valueAsNumber
  const valid = Number.isInteger(rounds) && rounds >= 1 && rounds <= 12
  for (const radio of radios()) radio.checked = radio.value === mode
  el("controls").disabled = locked
  const reason = valid ? "" : "Choose 1 to 12 rounds."
  notice("error", actionError || (clusterBusy ? "Another training run is in progress in Nexo." : !running() && reason))
  el("start").hidden = !!running()
  el("start").disabled = locked || !!reason
  el("stop").hidden = !running()
  el("stop").disabled = pending || !online
  drawNetwork(findRun(), valid ? rounds : 0)
  drawResults(findRun())
}

async function request(path, payload) {
  if (!visible()) throw Error()
  const response = await fetch(base + path, {
    cache:"no-store", signal:AbortSignal.timeout(30000),
    ...(payload === undefined ? {} : {
      method:"POST", headers:{"X-Nexo":"1","Content-Type":"application/json"}, body:JSON.stringify(payload),
    }),
  })
  if (!response.ok) throw Error(response.status === 409 ? "conflict" : "failed")
  return response.json()
}

async function sync(action, payload) {
  if (!visible() || pending) return
  clearTimeout(timer)
  const id = ++requestId
  if (action) {
    pending = true
    actionError = ""
    render()
  }
  try {
    const result = await request(action || "state", payload)
    if (visible() && id === requestId) apply(result)
  } catch (error) {
    if (!visible() || id !== requestId) return
    if (action) {
      actionError = error.message === "conflict" ? "Another job is active. Check its status before retrying."
        : "Couldn’t confirm that request. Check the status before trying again."
    } else {
      online = false
      notice("loading","Can’t reach the training service. Retrying…")
    }
  } finally {
    if (action) pending = false
    if (visible()) {
      render()
      timer = setTimeout(() => sync(), action || running() ? 600 : 4500)
    }
  }
}

function activate() {
  clearTimeout(timer)
  ++requestId
  if (visible()) sync()
  else if (location.hash === "#comunidad") {
    el("workspace").hidden = true
    notice("loading", "Community training is unavailable on this coordinator.")
  }
}

export function setupCommunity() {
  const root = document.getElementById("comunidad")
  root.innerHTML = markup()
  document.addEventListener("click", event => {
    const target = event.target.closest("[data-community-view]")
    if (target && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
      fromExample = target.hasAttribute("data-community-example")
    }
  })
  window.addEventListener("hashchange", activate)
  for (const radio of radios()) radio.onchange = () => {
    mode = radio.value
    actionError = ""
    select(null)
    render()
  }
  el("rounds").oninput = () => {
    select(null)
    actionError = ""
    render()
  }
  el("form").onsubmit = event => {
    event.preventDefault()
    if (el("start").disabled) return
    const rounds = el("rounds").valueAsNumber
    sync("start", {mode, rounds})
  }
  el("stop").onclick = () => sync("stop", {})
  el("history").onchange = () => {
    actionError = ""
    select(state.runs.find(r => r.id === el("history").value))
    render()
  }
  el("message").oninput = () => notice("prediction","")
  el("predict").onsubmit = async event => {
    event.preventDefault()
    const id = selection, text = el("message").value.trim()
    if (!id || testing) return
    if (!text) return notice("prediction","Enter a synthetic message.")
    testing = true
    el("compare").disabled = true
    notice("prediction", "Comparing…")
    try {
      const r = await request("predict", {id, text})
      if (r.id === selection && text === el("message").value.trim()) {
        notice("prediction", `Base model · ${labels[r.base_label]} (${pct(r.base_confidence)})\nFine-tuned · ${labels[r.label]} (${pct(r.confidence)})`)
      }
    } catch {
      if (id === selection) notice("prediction","Couldn’t compare predictions. Check the local service.")
    } finally {
      testing = false
      render()
    }
  }
}

export function updateCommunity(s) {
  const available = !!s.capabilities?.business
  const busy = active(s)
  if (enabled !== available) {
    enabled = available
    activate()
  }
  if (busy !== clusterBusy) {
    clusterBusy = busy
    if (visible()) render()
  }
}
