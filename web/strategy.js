import {forecastFor} from "./forecast.js"
import {active, esc, num} from "./report.js"

const names = {fedavg:"Data parallel", pipeline:"Pipeline"}
const byId = id => document.getElementById(id)
const label = (n, word, plural = word + "s") => num(n, 0) + " " + (n === 1 ? word : plural)
const inSeconds = n => n == null ? "No history" : num(n, 2)+" s"

function scenario(row) {
  if(row.action === "wait") return '<div class="sim-result">Wait for a node to reconnect.</div>'
  // Boxes are logical partitions, grouped into dispatch waves. Never invent device names.
  const shown = Math.min(row.partitions, 16)
  const waves = []
  for(let start=0; start<shown; start+=row.workers) {
    const cells = Array.from({length:Math.min(row.workers, shown-start)}, (_, i)=>
      '<span class="sim-chunk">'+(start+i+1)+'</span>').join("")
    waves.push('<span class="sim-batch">'+cells+'</span>')
  }
  const compute = row.compute_seconds == null ? "" : " · "+inSeconds(row.compute_seconds)+" estimated compute time"
  return '<div class="sim-result">'+label(row.workers,"node")+' · '+label(row.waves,"wave")+compute+
    '</div><div class="sim-sequence" aria-hidden="true">'+waves.join('<span>→</span>')+
    (shown < row.partitions ? "…" : "")+'</div>'
}

export function mount(product, onPlan, run) {
  const engine = byId("engine")
  const option = new Option("Auto · Choose by performance","auto")
  engine.prepend(option)
  const link = document.createElement("link")
  link.rel = "stylesheet"
  link.href = "/strategy.css"
  document.head.append(link)
  const card = document.createElement("section")
  card.id = "strategy"
  card.setAttribute("aria-labelledby", "strategy-title")
  card.innerHTML = '<div class="strategy-head"><strong id="strategy-title">Cluster plan</strong>'+
    '<span id="strategy-count"></span></div><p id="strategy-why" aria-live="polite"></p>'+
    '<div id="strategy-summary"></div><div id="strategy-forecast" hidden></div>'+
    '<details><summary>Compare engines and simulate a node leaving</summary>'+
    '<div id="strategy-choices"></div><div id="strategy-parity" hidden>'+
    '<p id="check-note" role="status"></p>'+
    '<button type="button" class="btn" id="check-stages">Verify local stages</button></div>'+
    '<div id="strategy-sim"></div></details>'
  engine.after(card)
  let serial = 0, lastKey, running, actual = "fedavg", lastPlan
  let expires = 0, blocked = false, verified = false, latestState
  const auto = () => engine.value === "auto"
  const verify = byId("check-stages")
  verify.onclick = () => run("Checking both local layouts against the full model…",async()=>{
    verify.disabled = true
    serial++
    try {
      await product("verify-pipeline",{})
      await update(latestState,true)
    } finally { verify.disabled = false }
  })
  const forecast = byId("strategy-forecast")
  function showForecast(state, report) {
    forecast.hidden = true
    if(!state?.run || state.run !== running || actual !== "fedavg") return
    const next = report?.next
    if(active(state) && next && next.round === state.history?.at(-1)?.round + 1) {
      const range = next.seconds_range.map(inSeconds).join(" to ")
      forecast.textContent = "Round "+next.round+" forecast · "+inSeconds(next.seconds)+
        " · "+num(next.correct)+" of "+num(next.total)+" correct on validation. "+
        label(next.seen,"comparable run")+" suggest "+range+" at this pace."
    } else if(state.status === "completed" && report?.scored) {
      forecast.textContent = "Mean absolute error over "+label(report.scored,"forecast")+" · "+
        inSeconds(report.seconds_mae)+" for the model, "+inSeconds(report.pace_mae)+
        " for recent pace. Validation count off by "+num(report.correct_mae,2)+" on average."
    } else return
    forecast.hidden = false
  }
  function render(plan, state) {
    verified = !!plan.local_check
    byId("strategy-parity").hidden = active(state || {}) || !(plan.can_verify || verified)
    verify.hidden = verified
    byId("check-note").textContent = verified
      ? "Local check passed · "+plan.local_check.steps+" synthetic steps. Choose Pipeline manually to record its runtime."
      : "Compare two synthetic training steps on this machine. No files from your task are used."
    const {local, options, scenarios} = plan
    const choice = options.find(x=>x.engine === plan.engine)
    const ongoing = state && running === state.run && active(state)
    const nodes = ongoing && choice?.engine === "fedavg"
      ? (state.workers || []).filter(w=>w.status !== "offline" && w.enabled !== false).length : plan.workers
    byId("strategy-count").textContent = label(nodes,"node") + (local ? " · 1 machine" : " · VPN")
    byId("strategy-title").textContent = choice ? (ongoing ? "Running · " : "Plan · ")+names[choice.engine] : "Waiting"
    byId("strategy-why").textContent = nodes !== plan.workers
      ? "The cluster changed during this run. The initial plan used "+label(plan.workers,"node")+"."
      : plan.reason
    let summary = []
    if(choice?.seconds != null) summary.push(inSeconds(choice.seconds)+" estimated · "+label(choice.seen,"measurement"))
    else if(choice) summary.push("No comparable runs yet.")
    if(ongoing && state.history?.length > 1) {
      const done = state.history.length - 1
      if(state.elapsed > 0 && state.rounds > done)
        summary = ["About "+inSeconds(state.elapsed/done*(state.rounds-done))+" left at this pace."]
    }
    const retries = (state?.history || []).reduce((sum,h)=>sum+Math.max(0,(h.attempts || 0)-(h.partitions || 0)),0)
    if(retries && state?.run && state.run === running) summary.push(label(retries,"retry","retries")+" in this run.")
    if(!plan.saved) summary.push("History is available only for this session.")
    if(plan.last?.run && plan.last.run === running && plan.last.retried) summary.push("Nexo requested a restart from the last saved round.")
    if(plan.last?.run && plan.last.run === running && plan.last.interrupted) summary.push("Monitoring stopped. Check the run status.")
    byId("strategy-summary").textContent = summary.join(" ")
    showForecast(state, forecastFor(state) || (plan.last?.run === running ? plan.last?.dynamics : null))
    byId("strategy-choices").innerHTML = options.map(o=>'<div><b>'+names[o.engine]+'</b><span>'+
        esc(o.reason || inSeconds(o.seconds))+'</span></div>').join("")
    const [a,b] = scenarios
    byId("strategy-sim").innerHTML = a ?
      '<div class="sim-title">Data parallel · '+label(a.partitions,"batch","batches")+' per round</div>'+
      '<div class="sim-compare"><div><b>Current cluster</b>'+scenario(a)+'</div><div><b>If a node leaves</b>'+scenario(b)+'</div></div>'+
      '<p>Both scenarios use the same batches. '+(local ? "Local nodes share one GPU. " : "")+
      (a.payload_bytes == null ? "" : num(a.payload_bytes/1048576,1)+" MiB of adapter data over "+label(plan.rounds,"round")+
        ", excluding text and retries.")+'</p>' : ""
  }

  async function update(state, force=false) {
    latestState = state
    card.hidden = !auto()
    const key = JSON.stringify([state?.status, state?.run, state?.capabilities,
      (state?.workers || []).map(w=>[w.id,w.status !== "offline",w.enabled]), byId("data-kind").value])
    if(!auto()) { serial++; lastKey = null; blocked = false; return }
    if(!force && (document.hidden || card.closest("[hidden]"))) return
    if(state?.run && state.run === running && lastPlan && active(state)) {
      render(lastPlan,state)
      return
    }
    // A business job or a second browser can take the training lock without
    // changing FedAvg's state. Poll only while this preview is on screen.
    if(!force && key === lastKey && performance.now() < expires) return
    expires = performance.now() + 3500
    lastKey = key
    const requestId = ++serial
    forecast.hidden = true
    if(byId("data-kind").value !== "demo") {
      blocked = false
      onPlan()
      showForecast(state, forecastFor(state))
      byId("strategy-title").textContent = "Plan for your data"
      byId("strategy-why").textContent = "When you press Play, Nexo checks your files before choosing an engine."
      byId("strategy-count").textContent = ""
      byId("strategy-summary").textContent = ""
      card.querySelector("details").hidden = true
      return
    }
    try {
      const recommendation = await product("plan",{rounds:8})
      if(serial === requestId && auto()) {
        card.querySelector("details").hidden = false
        blocked = !recommendation.engine
        render(recommendation, state)
        onPlan()
      }
    } catch {
      if(serial === requestId) {
        lastKey = null
        blocked = false
        onPlan()
        byId("strategy-title").textContent = "Estimate unavailable"
        byId("strategy-why").textContent = "The cluster did not respond. Press Play to check availability again."
        byId("strategy-summary").textContent = ""
        card.querySelector("details").hidden = true
      }
    }
  }

  return {
    auto, update, blocked:()=>auto() && blocked,
    managed:()=>auto() || (verified && engine.value === "pipeline"),
    engine:()=>auto() ? actual : engine.value,
    select(state) {
      if(!active(state || {})) {
        if(engine.value !== "auto") actual = engine.value
        engine.value = "auto"
      }
      update(state,true)
    },
    async launch(body) {
      serial++
      const result = await product("play",auto() ? body : {...body,measure_pipeline:true})
      actual = result.plan.engine
      running = result.state.run
      lastPlan = result.plan
      lastKey = null
      card.querySelector("details").hidden = false
      render(lastPlan,result.state)
      return result.state
    }
  }
}
