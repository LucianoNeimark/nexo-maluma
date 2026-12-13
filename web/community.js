import {active, esc, icon, num, pct} from "./report.js"

const base = "/red/api/"
const el = id => document.getElementById("community-" + id)
const modes = {
  community: ["Community", "HandCoins", "Three contributors use verified synthetic data and earn demo credits."],
  private: ["Private team", "ShieldCheck", "Your team receives the examples and keeps the trained model."],
  federated: ["Federated", "Network", "Each partner keeps its text and sends model updates to the coordinator."],
}
const labels = {envios:"Shipping", pagos:"Payments", devoluciones:"Returns", cuenta:"Account"}
const statuses = {running:"Training", completed:"Complete", failed:"Failed", stopped:"Stopped"}
const name = id => state?.accounts.find(a => a.id === id)?.name || "Project"
const sponsorOf = run => run?.sponsor || "project"
const credits = n => n + (n === 1 ? " credit" : " credits")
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
let fromExample = false, latestRequested = false
let mode = "community", sponsor = "project", selection = null
let online = false, pending = false, testing = false, clusterBusy = false
let actionError = ""

function markup() {
  return `
    <div class="intro">
      <div><h1>Community</h1><p id="community-intro"></p></div>
      <div class="switch" role="group" aria-label="Community view">
        <button id="community-train" data-community-view="train">${icon("Layers3")}Train a model</button>
        <button id="community-contribute" data-community-view="contribute">${icon("Cpu")}Contribute compute</button>
      </div>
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
                <label id="community-account">Pay with<select id="community-sponsor"></select></label>
                <label>Rounds<input id="community-rounds" type="number" min="1" max="12" step="1" value="8" required></label>
              </div>
            </fieldset>
            <div class="split cm-cost"><span id="community-quote"></span><b id="community-cost"></b></div>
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
      <div id="community-contributions" hidden>
        <section class="panel cm-book">
          <div class="phead"><h2>Demo balances</h2><span class="pill">Local simulation</span></div>
          <p>Three nodes each earn one credit per round when a community run finishes. Use a node’s credits to fund a new run with the other three accounts.</p>
          <div id="community-balances"></div>
          <div class="cm-note">The project starts with 120 demo credits. Credits have no cash value. Stopped or failed runs cost nothing.</div>
        </section>
        <div class="cm-details">
          <section class="panel">
            <h2>Contributions</h2>
            <div id="community-transfers"></div>
          </section>
          <section class="panel">
            <h2>Join with your Mac</h2>
            <p>For a real contribution, join an invited group on its encrypted VPN. Ask the coordinator for a private IP, a slot from 1 to 3 and a session key.</p>
            <p>In the prepared repo, double-click <b>empresas/Aportar a Nexo.command</b>. Follow the prompts to contribute to one job.</p>
            <details><summary>Join from Terminal instead</summary>
            <p>Replace the example IP and slot. Enter the key only at the terminal prompt.</p>
            <pre>.venv/bin/python -B empresas/nodo.py --url http://100.90.0.1:8791 --slot 1 --mode community --once</pre></details>
            <p>The coordinator must be running in community mode. Your Mac uses the verified sample and shares its model updates. Press Ctrl+C to disconnect.</p>
          </section>
        </div>
      </div>
    </div>`
}

function view(contribute) {
  el("training").hidden = contribute
  el("contributions").hidden = !contribute
  el("train").setAttribute("aria-pressed", String(!contribute))
  el("contribute").setAttribute("aria-pressed", String(contribute))
  el("intro").textContent = contribute
    ? "See what each node earned and use those credits for training."
    : "Train a support classifier with three local nodes and compare it with the base model."
}

function select(run) {
  if (selection !== run?.id) notice("prediction", "")
  selection = run?.id || null
  if (run) {
    mode = run.mode
    sponsor = sponsorOf(run)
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
  else if (latestRequested) select(state.runs[0])
  else if (fromExample) {
    mode = "community"
    sponsor = "project"
    select(null)
    el("rounds").value = 8
  } else if (first) select(state.runs.find(r => r.mode === mode))
  fromExample = latestRequested = false
  el("source").textContent = next.repo.name + " · " + next.repo.file + ":" + next.repo.line
  render()
}

function drawNetwork(run, rounds) {
  const status = run?.status
  const steps = run?.rounds ?? rounds
  const baseScore = run?.history[0]
  const last = run?.history.length > 1 ? run.history.at(-1) : null
  const done = last?.round || 0
  const nodes = run?.nodes ?? (mode === "community"
    ? ["node1","node2","node3"].map(id => ({id:id === sponsor ? "project" : id}))
    : (mode === "private" ? ["Team 1","Team 2","Team 3"] : ["Tienda Sur","Casa Río","Punto Norte"]).map(name => ({name})))
  replace("nodes", nodes.map((node,i) => {
    const title = mode === "community" ? name(node.account || node.id || "node"+(i+1))
      : mode === "private" ? "Team " + (i+1) : node.name
    const updated = status === "running" && run.round && node.round === run.round
    let detail = (node.samples ?? [54,53,53][i]) + " examples"
    if (status === "running") detail = updated ? "Update received" : node.round ? "Round "+node.round+" done" : "Preparing"
    const reward = mode === "community" && (status === "completed" ? "+"+node.credits : !run ? "+"+rounds : "")
    return `<div class="cm-node${updated ? ' cm-updated' : ''}">${icon(updated ? "CheckCircle2" : "Laptop")}
      <div><b>${esc(title)}</b><small>${esc(detail)}</small></div>
      ${reward ? `<span>${esc(reward)}<small>${run ? "earned" : "planned"}</small></span>` : ""}</div>`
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
      : run.status === "stopped" ? "Stopped. No credits changed hands." : "Run failed. Check the coordinator and try again.")
  }
  const last = run.history.at(-1)
  const cost = run.mode === "community" ? name(sponsorOf(run)) + " paid " + credits(run.credits) + ". " : ""
  notice("outcome", cost + (Number.isInteger(last?.over_threshold)
    ? `At a 90% threshold, ${last.over_threshold} of ${last.total} messages would stay local, including ${last.wrong_over_threshold} incorrect predictions.` : ""))
  el("compare").disabled = pending || testing || !online
  for (const file of ["patch","adapter","report"]) el(file).href = base + "runs/" + encodeURIComponent(run.id) + "/" + file
}

function drawAccounts(locked) {
  replace("balances", state.accounts.map(a => `
    <div class="cm-balance">
      <b>${icon(a.id === "project" ? "Boxes" : "Laptop")}${esc(a.name)}</b>
      <span>Earned<strong>${a.earned}</strong></span>
      <span>Spent<strong>${a.spent}</strong></span>
      <span>Balance<strong>${a.balance}</strong></span>
      <button class="btn" data-use="${esc(a.id)}" aria-label="Use credits from ${esc(a.name)}"
        ${locked || a.balance < 3 ? "disabled" : ""}>Use credits ${icon("ArrowRight")}</button>
    </div>`).join(""))
  const jobs = state.runs.filter(r => r.mode === "community" && r.status === "completed")
  replace("transfers", jobs.length ? jobs.map(r => `<div class="cm-receipt">
    <b>${esc(name(sponsorOf(r)))} paid ${credits(r.credits)}</b><small>${esc(r.id.slice(0,6))} · ${slot(r.rounds)}</small>
    <p>${r.nodes.map((n,i) => esc(name(n.account || "node"+(i+1))) + " +" + n.credits).join(" · ")}</p>
    </div>`).join("") : '<p>Complete a community run to see which account paid and what each node earned.</p><button class="btn" data-community-view="train">Train a model</button>')
}

function render() {
  if (!state) return
  const locked = !!running() || pending || !online || clusterBusy
  const rounds = el("rounds").valueAsNumber
  const valid = Number.isInteger(rounds) && rounds >= 1 && rounds <= 12
  const cost = mode === "community" ? 3 * rounds : 0
  const balance = state.accounts.find(a => a.id === sponsor)?.balance ?? 0
  replace("sponsor", state.accounts.map(a => `<option value="${esc(a.id)}">${esc(a.name)} · ${credits(a.balance)}</option>`).join(""))
  el("sponsor").value = sponsor
  el("account").hidden = mode !== "community"
  for (const radio of radios()) radio.checked = radio.value === mode
  el("controls").disabled = locked
  el("quote").textContent = mode === "community" ? "Demo cost · 3 per round" : "Demo cost"
  el("cost").textContent = valid ? credits(cost) : "—"
  const reason = !valid ? "Choose 1 to 12 rounds." : cost > balance
    ? "Reduce the rounds or choose a different account. You need at least 3 credits for one round." : ""
  notice("error", actionError || (clusterBusy ? "Another training run is in progress in Nexo." : !running() && reason))
  el("start").hidden = !!running()
  el("start").disabled = locked || !!reason
  el("stop").hidden = !running()
  el("stop").disabled = pending || !online
  drawNetwork(findRun(), valid ? rounds : 0)
  drawResults(findRun())
  drawAccounts(locked)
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

function configure(sponsorId) {
  actionError = ""
  sponsor = sponsorId
  if (sponsor !== "project") {
    const available = state.accounts.find(a => a.id === sponsor).balance
    if (available >= 3) el("rounds").value = Math.min(12, Math.floor(available / 3), el("rounds").valueAsNumber || 8)
  }
  select(null)
  render()
}

export function setupCommunity() {
  const root = document.getElementById("comunidad")
  root.innerHTML = markup()
  view(false)
  document.addEventListener("click", event => {
    const target = event.target.closest("[data-community-view]")
    if (target && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
      fromExample = target.hasAttribute("data-community-example")
      latestRequested = target.id === "home-community-status"
      view(target.dataset.communityView === "contribute")
    }
  })
  window.addEventListener("hashchange", activate)
  el("balances").onclick = event => {
    const button = event.target.closest("[data-use]")
    if (!button || button.disabled) return
    mode = "community"
    configure(button.dataset.use)
    view(false)
    el("sponsor").focus()
  }
  for (const radio of radios()) radio.onchange = () => {
    mode = radio.value
    configure("project")
  }
  el("sponsor").onchange = () => configure(el("sponsor").value)
  el("rounds").oninput = () => {
    select(null)
    actionError = ""
    render()
  }
  el("form").onsubmit = event => {
    event.preventDefault()
    if (el("start").disabled) return
    const rounds = el("rounds").valueAsNumber
    sync("start", {mode, rounds, sponsor, budget:mode === "community" ? rounds * 3 : 0})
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
