import {active, esc, num} from "./report.js"

const names = {fedavg:"Por datos", pipeline:"Por capas"}
const byId = id => document.getElementById(id)
const label = (n, word) => n + " " + word + (n === 1 ? "" : "s")
const inSeconds = n => n == null ? "Sin historial" : num(n, 2)+" s"

function scenario(row) {
  if(row.action === "wait") return '<div class="sim-result">Hay que esperar a que vuelva un nodo.</div>'
  // Boxes are logical partitions, grouped into dispatch waves. Never invent device names.
  const shown = Math.min(row.partitions, 16)
  const waves = []
  for(let start=0; start<shown; start+=row.workers) {
    const cells = Array.from({length:Math.min(row.workers, shown-start)}, (_, i)=>
      '<span class="sim-chunk">'+(start+i+1)+'</span>').join("")
    waves.push('<span class="sim-batch">'+cells+'</span>')
  }
  const compute = row.compute_seconds == null ? "" : " · "+inSeconds(row.compute_seconds)+" de cálculo estimado"
  return '<div class="sim-result">'+label(row.workers,"nodo")+' · '+label(row.waves,"tanda")+compute+
    '</div><div class="sim-sequence" aria-hidden="true">'+waves.join('<span>→</span>')+
    (shown < row.partitions ? "…" : "")+'</div>'
}

export function mount(product) {
  const engine = byId("engine")
  const option = new Option("Automático · Elegir por rendimiento","auto")
  engine.prepend(option)
  const link = document.createElement("link")
  link.rel = "stylesheet"
  link.href = "/strategy.css"
  document.head.append(link)
  const card = document.createElement("section")
  card.id = "strategy"
  card.setAttribute("aria-labelledby", "strategy-title")
  card.innerHTML = '<div class="strategy-head"><strong id="strategy-title">Plan del grupo</strong>'+
    '<span id="strategy-count"></span></div><p id="strategy-why" aria-live="polite"></p>'+
    '<div id="strategy-summary"></div><details><summary>Ver alternativas y simular una baja</summary>'+
    '<div id="strategy-choices"></div><div id="strategy-sim"></div></details>'
  engine.after(card)
  let serial = 0, lastKey, running, actual = "fedavg", lastPlan
  const auto = () => engine.value === "auto"
  function render(plan, state) {
    const {local, options, scenarios} = plan
    const choice = options.find(x=>x.engine === plan.engine)
    const ongoing = state && running === state.run && active(state)
    const nodes = ongoing && choice?.engine === "fedavg"
      ? (state.workers || []).filter(w=>w.status !== "offline" && w.enabled !== false).length : plan.workers
    byId("strategy-count").textContent = label(nodes,"nodo") + (local ? " · 1 Mac" : " · VPN")
    byId("strategy-title").textContent = choice ? (ongoing ? "En curso · " : "Plan · ")+names[choice.engine] : "En espera"
    byId("strategy-why").textContent = nodes !== plan.workers
      ? "El grupo cambió durante la corrida. El plan inicial tenía "+label(plan.workers,"nodo")+"."
      : plan.reason
    let summary = []
    if(choice?.seconds != null) summary.push(inSeconds(choice.seconds)+" estimados · "+(choice.seen === 1 ? "1 medición" : choice.seen+" mediciones"))
    else if(choice) summary.push("Falta medir una corrida comparable.")
    if(ongoing && state.history?.length > 1) {
      const done = state.history.length - 1
      if(state.elapsed > 0 && state.rounds > done)
        summary = ["Quedan unos "+inSeconds(state.elapsed/done*(state.rounds-done))+" al ritmo actual."]
    }
    const retries = (state?.history || []).reduce((sum,h)=>sum+Math.max(0,(h.attempts || 0)-(h.partitions || 0)),0)
    if(retries && state?.run && state.run === running) summary.push(label(retries,"reintento")+" en esta corrida.")
    if(!plan.saved) summary.push("Historial disponible solo durante esta sesión.")
    if(plan.last?.run && plan.last.run === running && plan.last.retried) summary.push("Se pidió retomar la última ronda guardada.")
    if(plan.last?.run && plan.last.run === running && plan.last.interrupted) summary.push("Supervisión interrumpida. Revisá el estado.")
    byId("strategy-summary").textContent = summary.join(" ")
    byId("strategy-choices").innerHTML = options.map(o=>'<div><b>'+names[o.engine]+'</b><span>'+
        esc(o.reason || inSeconds(o.seconds))+'</span></div>').join("")
    const [a,b] = scenarios
    byId("strategy-sim").innerHTML = a ?
      '<div class="sim-title">Por datos · '+a.partitions+' lotes por ronda</div>'+
      '<div class="sim-compare"><div><b>Grupo actual</b>'+scenario(a)+'</div><div><b>Si sale un nodo</b>'+scenario(b)+'</div></div>'+
      '<p>Simulación con los mismos lotes. '+(local ? "En esta Mac los procesos comparten la GPU. " : "")+
      (a.payload_bytes == null ? "" : num(a.payload_bytes/1048576,1)+" MiB de adaptadores en "+plan.rounds+
        " rondas antes de sumar textos y reintentos.")+'</p>' : ""
  }

  async function update(state, force=false) {
    card.hidden = !auto()
    const key = JSON.stringify([state?.status, state?.run, state?.capabilities,
      (state?.workers || []).map(w=>[w.id,w.status !== "offline",w.enabled]), byId("data-kind").value])
    if(!auto()) { serial++; lastKey = null; return }
    if(state?.run && state.run === running && lastPlan && active(state)) {
      render(lastPlan,state)
      return
    }
    if(!force && key === lastKey) return
    lastKey = key
    const requestId = ++serial
    if(byId("data-kind").value !== "demo") {
      byId("strategy-title").textContent = "Plan con tus datos"
      byId("strategy-why").textContent = "Al dar Play validamos tus archivos antes de elegir el motor."
      byId("strategy-count").textContent = ""
      byId("strategy-summary").textContent = ""
      card.querySelector("details").hidden = true
      return
    }
    try {
      const recommendation = await product("plan",{rounds:8})
      if(serial === requestId && auto()) {
        card.querySelector("details").hidden = false
        render(recommendation, state)
      }
    } catch {
      if(serial === requestId) {
        lastKey = null
        byId("strategy-title").textContent = "Sin pronóstico"
        byId("strategy-why").textContent = "No se pudo consultar al grupo. Play vuelve a comprobar la disponibilidad."
        byId("strategy-summary").textContent = ""
        card.querySelector("details").hidden = true
      }
    }
  }

  return {
    auto, update,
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
      const result = await product("play",body)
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
