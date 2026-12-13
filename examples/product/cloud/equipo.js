const $ = id => document.getElementById(id)
const operator = /^nxo_[A-Za-z0-9_-]{43}$/
const invitation = /^nxw_[A-Za-z0-9_-]{43}$/
const denied = "El acceso venció o fue rechazado. Volvé a ingresar con tu clave."
const formatTime = at => new Date(at).toLocaleTimeString("es-AR", {hour:"2-digit", minute:"2-digit",hourCycle:"h23"})
const running = s => !!s?.queued || s?.status === "training" || s?.status === "evaluating"
const element = (tag, text) => {
  const node = document.createElement(tag)
  if (text != null) node.textContent = text
  return node
}
function message(text="") {
  $("message").textContent = text
  $("message").hidden = !text
  if (text) $("message").scrollIntoView({block:"nearest"})
}

let secret = "", state, signature, changedAt = 0, watchUntil = 0
let generation = 0, request, timer, expiryTimer, lastCheck
function resetFile() {
  $("operator-file").value = ""
  $("file-label").textContent = "Elegir archivo privado"
}
function forgetInvite() {
  clearTimeout(expiryTimer)
  $("invite-code").value = ""
  $("invite-code").type = "password"
  $("copy-status").textContent = ""
  $("issued").hidden = true
}
function leave() {
  generation++
  clearTimeout(timer)
  request?.abort()
  request = null
  secret = ""
  state = signature = lastCheck = null
  watchUntil = 0
  forgetInvite()
  resetFile()
  $("operator-key").value = ""
  $("team").hidden = true
  $("logout").hidden = true
  $("access").hidden = false
  $("enter").disabled = false
  $("run-form").reset()
  $("decisions").open = false
  $("forecast-details").open = false
  $("choice").textContent = $("comparison").textContent = ""
  $("allocation").replaceChildren()
  $("validation").open = false
  clearValidation()
  message()
}
$("logout").onclick = leave
window.addEventListener("pagehide", leave)

function accessFile() {
  const file = $("operator-file").files[0]
  return file?.name === "nexo-equipo.txt" && file.size > 0 && file.size <= 128 ? file : null
}
$("operator-file").onchange = () => {
  message()
  $("operator-key").value = ""
  if (!accessFile()) {
    resetFile()
    message("Elegí el archivo de texto nexo-equipo.txt de tu equipo.")
    return
  }
  $("file-label").textContent = "nexo-equipo.txt · Cambiar"
}
$("operator-key").oninput = resetFile
$("access-form").onsubmit = async event => {
  event.preventDefault()
  if ($("enter").disabled) return
  const token = generation
  $("enter").disabled = true
  const file = accessFile()
  let key = ""
  try {
    key = (file ? await file.text() : $("operator-key").value).trim()
  } catch { /* Invalid files do not leave this tab. */ }
  if (token !== generation) return
  resetFile()
  $("operator-key").value = ""
  if (!operator.test(key)) {
    message("Revisá el archivo o la clave de operador.")
    $("enter").disabled = false
    return
  }
  secret = key
  await send("state")
}

function renderAgent(s) {
  const actions = s.decisions || []
  const latest = actions.at(-1)
  $("decision").textContent = latest?.action || (running(s) ? "Siguiendo la corrida" : "Listo para coordinar")
  $("why").textContent = latest?.why || (running(s) ? "" : "Elegí el objetivo o invitá a otra Mac.")
  const recovered = (s.history || []).findLast(h => h.reassigned > 0 && h.samples === 160)
  const receipt = $("recovery")
  receipt.hidden = !recovered
  if (recovered) {
    const elapsed = recovered.recoverySeconds
    const wait = elapsed > 0 ? " "+elapsed.toLocaleString("es-AR",{maximumFractionDigits:1})+" s después de la última señal" : ""
    const action = recovered.reassigned === 1 ? "Reasigné un lote"+wait : "Reasigné trabajo "+recovered.reassigned+" veces"
    receipt.textContent = "Ronda "+recovered.round+" · "+action+". Completé los 160 ejemplos sin duplicados."
  } else receipt.textContent = ""
  $("decisions").hidden = actions.length < 2
  $("log").replaceChildren(...actions.slice(0,-1).reverse().map(action => {
    const li = element("li")
    li.append(element("time",formatTime(action.at)), element("b",action.action), element("p",action.why))
    return li
  }))
}

const seconds = value => value.toLocaleString("es-AR",{maximumFractionDigits:2})+" s"
const predictedHits = value => Number.isFinite(value) && value >= 0 && value <= 40
const hits = value => value.toLocaleString("es-AR",{maximumFractionDigits:1})

function choiceReason(f) {
  const choice = f.choice
  switch (choice?.reason) {
    case "quality":
      return predictedHits(choice.expectedCorrect) && predictedHits(choice.alternativeCorrect) ?
        "Prioricé los aciertos. Estimé "+hits(choice.expectedCorrect)+" de 40 frente a "+hits(choice.alternativeCorrect)+" con la alternativa." :
        "Prioricé los aciertos previstos."
    case "balanced":
      return choice.confirmDelay ? "Mantengo el reparto parejo hasta confirmar la demora de entrega." :
        "Elegí un reparto parejo según los tiempos de cada nodo."
    case "speed":
      return Number.isFinite(f.equal) && f.equal-f.expected >= .01 ?
        "Estimé que este reparto tardaría "+seconds(f.equal-f.expected)+" menos que el parejo." :
        "Prioricé el tiempo de la ronda."
    case "solo":
      return "Asigné todos los mensajes al único nodo disponible."
    default: return ""
  }
}

function renderForecast(s) {
  const f = Array.isArray(s.forecasts) && s.forecasts.at(-1)
  const duration = value => Number.isFinite(value) && value >= 0
  $("forecast").hidden = !f || !duration(f.expected)
  if ($("forecast").hidden) {
    $("forecast-details").open = false
    return
  }
  $("forecast-title").textContent = "Predicción de la ronda "+f.round
  $("choice").textContent = choiceReason(f)
  $("interrupted").hidden = !f.interrupted
  const observed = duration(f.actual)
  const max = Math.max(f.expected, observed ? f.actual : 0) || 1
  $("expected-bar").max = $("actual-bar").max = max
  $("expected-bar").value = f.expected
  $("expected").textContent = seconds(f.expected)
  $("actual-bar").hidden = !observed
  if (observed) $("actual-bar").value = f.actual
  $("actual").textContent = observed ? seconds(f.actual) :
    running(s) && !f.interrupted ? "Pendiente" : "Sin dato"

  const info = []
  if (Number.isInteger(f.candidates) && f.candidates > 0)
    info.push(f.candidates===1 ? "Un reparto posible." : f.candidates.toLocaleString("es-AR")+" repartos posibles.")
  const sizes = Array.isArray(f.sizes) && f.sizes.length <= 20 && f.sizes.every(n=>count(n) && n>0) ? f.sizes : []
  $("allocation").hidden = sizes.length < 2
  $("allocation").replaceChildren(...sizes.map(n => {
    const segment = element("i")
    segment.style.flexGrow = n
    return segment
  }))
  if (sizes.length) info.push("Ejemplos por nodo en el plan elegido · "+sizes.join(" + ")+".")
  if (predictedHits(f.choice?.expectedCorrect) && count(f.choice.seen) && f.choice.seen) {
    const basis = plural(f.choice.seen,"ronda comparable","rondas comparables")
    info.push(f.choice.reason === "quality" ? "La estimación de aciertos se basa en "+basis+"." :
      "Estimé "+hits(f.choice.expectedCorrect)+" aciertos sobre 40 a partir de "+basis+".")
  }
  if (f.choice?.reason === "quality" && duration(f.choice.alternativeSeconds))
    info.push("Tiempo estimado de la alternativa · "+seconds(f.choice.alternativeSeconds)+".")
  if (duration(f.equal) && f.equal !== f.choice?.alternativeSeconds)
    info.push("Tiempo estimado con reparto uniforme · "+seconds(f.equal)+".")
  if (f.interrupted) info.push(observed ? "La interrupción puede haber alargado la ronda." : "La ronda se interrumpió antes de completar la medición.")
  $("forecast-details").hidden = !info.length
  $("comparison").textContent = info.join(" ")
}

const count = n => Number.isSafeInteger(n) && n >= 0
const plural = (n,one,many) => n + " " + (n===1 ? one : many)

// Independent, on-demand snapshot. Never feed validation data into the live
// team renderer, its controls, invitation state or polling timer.
let validationRequest
function clearValidation() {
  validationRequest?.abort()
  validationRequest = null
  $("validation-status").textContent = ""
  $("validation-recovery").textContent = ""
  $("validation-history").replaceChildren()
  $("validation-history").hidden = $("validation-guide").hidden = true
  $("validation-refresh").disabled = false
}

function renderValidation(data) {
  const labels = {idle:"Todavía no hay pruebas", training:"Prueba en curso", evaluating:"Evaluando la prueba",
    stopped:"Prueba detenida", completed:"Prueba completa"}
  if (data?.validation !== true || !Object.hasOwn(labels, data.status) ||
      !Array.isArray(data.history) || data.history.length > 9 ||
      !data.history.every((h,i)=>h.round===i && h.total===40 && count(h.correct) && h.correct<=40)) throw Error()
  $("validation-status").textContent = data.queued ? "La prueba espera un nodo" : labels[data.status]
  $("validation-guide").hidden = !!data.history.length || running(data)
  const recovered = data.history.findLast(h=>h.round && h.samples===160 && count(h.reassigned) && h.reassigned)
  const history = $("validation-history")
  history.hidden = !data.history.length
  history.replaceChildren(...data.history.map(h=>{
    const row = element("li")
    if (h === recovered) row.className = "recovered"
    const bar = element("meter")
    bar.max = 40
    bar.value = h.correct
    bar.setAttribute("aria-hidden","true")
    row.append(element("small",h.round ? "Ronda "+h.round : "Modelo base"),element("b",h.correct+" / 40"),bar)
    return row
  }))
  if (recovered) {
    const elapsed = recovered.recoverySeconds
    const wait = Number.isFinite(elapsed) && elapsed > 0 ?
      " · "+seconds(elapsed)+" desde la última señal" : ""
    $("validation-recovery").textContent = "Ronda "+recovered.round+" · "+
      plural(recovered.reassigned,"lote reasignado","lotes reasignados")+wait+
      ". Se procesaron los 160 mensajes sin duplicados."
  }
}

async function readValidation() {
  if (!state || !secret || validationRequest || !$("validation").open) return
  clearValidation()
  const controller = new AbortController()
  validationRequest = controller
  const timeout = setTimeout(()=>controller.abort(),20000)
  $("validation-refresh").disabled = true
  $("validation-status").textContent = "Buscando la última prueba…"
  try {
    const response = await fetch("/api/nexo", {
      method:"POST", mode:"same-origin", credentials:"omit", cache:"no-store", redirect:"error",
      headers:{"Content-Type":"application/json","X-Nexo-Validation":"1",Authorization:"Bearer "+secret},
      body:JSON.stringify({op:"state",validation:true}), signal:controller.signal
    })
    if (!response.ok) throw Error()
    const data = await response.json()
    if (controller === validationRequest && $("validation").open) renderValidation(data)
  } catch {
    if (controller === validationRequest)
      $("validation-status").textContent = "No se pudo confirmar la prueba privada. Volvé a intentarlo."
  } finally {
    clearTimeout(timeout)
    if (controller === validationRequest) {
      validationRequest = null
      $("validation-refresh").disabled = false
    }
  }
}

$("validation").ontoggle = () => $("validation").open ? readValidation() : clearValidation()
$("validation-refresh").onclick = readValidation

function roundProgress(s) {
  const bar = $("progress")
  const training = s.status === "training"
  const complete = s.status === "completed"
  const samples = count(s.completedExamples) && count(s.totalExamples) && s.totalExamples>0
  const batches = count(s.done) && count(s.parts) && s.parts>0
  let detail = ""
  bar.hidden = true
  if (training && (samples || batches)) {
    // A departed worker may no longer be in the roster. The coordinator's
    // accepted count is authoritative, including work done before a handoff.
    const done = samples ? s.completedExamples : s.done
    const total = samples ? s.totalExamples : s.parts
    if (done <= total) {
      detail = done+" de "+total+(samples ? " mensajes" : " lotes")+" · "+Math.round(100*done/total)+" %"
      bar.max = total
      bar.value = done
      bar.hidden = false
    }
  } else if (s.status === "evaluating") {
    detail = "40 consultas"
  } else if (complete && s.round) {
    detail = "Evaluación finalizada"
  }
  bar.setAttribute("aria-valuetext",detail)
  $("parts").textContent = detail
  $("reassign").textContent = s.round && count(s.released) && s.released ?
    plural(s.released,"lote reasignado","lotes reasignados")+" en esta ronda." : ""
}

function renderNodes(s) {
  const online = s.nodes.filter(n=>n.online)
  drawNetwork(online,s.status)
  $("team").classList.toggle("many",s.nodes.length>4)
  const capacity = count(s.capacity) && s.capacity>=online.length ? " de "+s.capacity : ""
  $("online").textContent = online.length+capacity+" en línea"
  $("online").classList.toggle("connected",online.length>0)
  const verified = s.verifiedNodes
  $("verification").textContent = online.length && count(verified) && verified<=online.length ?
    "Huella de los datos confirmada por "+verified+" de "+online.length+" en línea."+
    (verified<online.length ? " Las versiones anteriores solo verifican en la Mac." : "") : ""
  const total = count(s.totalExamples) && s.totalExamples>0 ? s.totalExamples : null
  const known = s.nodes.reduce((n,node)=>n+(count(node.samples) ? node.samples : 0),0)
  const missing = count(s.completedExamples) ? s.completedExamples-known : 0
  $("contributions").textContent = s.round && s.nodes.length ?
    "Mensajes procesados en la ronda "+s.round+"."+
    (missing>0 ? " El total incluye "+plural(missing,"mensaje de nodos que salieron","mensajes de nodos que salieron")+"." : "") : ""
  $("nodes").replaceChildren(...s.nodes.map(node => {
    const line = element("div")
    line.setAttribute("role","listitem")
    line.className = "node " + (!node.online ? "away" : node.busy ? "working" : "ready")
    const title = element("div")
    title.append(element("b",node.name), element("small", !node.online ? "Sin conexión" :
      node.busy ? (s.status === "evaluating" ? "Evaluando" : "Entrenando") : "Disponible"))
    line.append(title)
    const stats = element("div")
    if (s.round && count(node.samples)) {
      if (total && node.samples<=total) {
        const bar = element("meter")
        bar.max = total
        bar.value = node.samples
        bar.setAttribute("aria-hidden","true")
        line.append(bar)
      }
      stats.append(element("b",plural(node.samples,"mensaje","mensajes")))
    }
    if (Number.isFinite(node.rate) && node.rate>=0) stats.append(element("small",
      node.rate.toLocaleString("es-AR",{maximumFractionDigits:1})+" mens./s"))
    line.append(stats)
    return line
  }))
  $("waiting").hidden = !!online.length
  $("waiting").textContent = running(s) ? "Invitá a tu equipo para que una Mac tome el trabajo pendiente." :
    "Podés pedir el entrenamiento ahora. Empezará cuando se conecte una Mac."
}

function diagram(container, viewBox, label) {
  const graph = document.createElementNS("http://www.w3.org/2000/svg","svg")
  graph.setAttribute("viewBox",viewBox)
  graph.setAttribute("role","img")
  graph.setAttribute("aria-label",label)
  $(container).replaceChildren(graph)
  return (tag, attrs, text) => {
    const node = document.createElementNS(graph.namespaceURI, tag)
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v)
    if (text != null) node.textContent = text
    graph.append(node)
  }
}

function drawNetwork(online,status) {
  const network = $("network")
  network.hidden = !online.length
  if (!online.length) {
    network.replaceChildren()
    return
  }
  // A common bus keeps paths clear of the device labels at any roster size.
  const cols = Math.min(5, online.length)
  const rows = Math.ceil(online.length/cols)
  const spacing = 320/cols
  const base = 15, stride = 64
  const draw = diagram("network","0 0 364 "+(rows*stride+10),
    online.map(n=>n.name+(n.busy ? " trabajando" : " disponible")).join(", "))
  const trunk = {stroke:"#a3afc4", fill:"none", "stroke-width":1.35}
  if (rows>1) draw("line",{...trunk,x1:16,x2:16,y1:base,y2:base+(rows-1)*stride})
  for (let row=0; row<rows; row++) {
    const y = base+row*stride
    const count = Math.min(cols,online.length-row*cols)
    draw("path",{...trunk,d:"M16 "+y+"H"+(40+(count-.5)*spacing)})
    if (row) draw("circle",{cx:16,cy:y,r:2.7,fill:"#a3afc4"})
  }
  draw("image",{href:"/logo.svg",x:2,y:1,width:28,height:28})
  online.forEach((node,i)=>{
    const x = 40 + (i%cols+.5)*spacing
    const y = base + Math.floor(i/cols)*stride
    const color = node.busy ? "#0055ed" : "#586579"
    draw("path",{d:"M"+x+" "+y+"v13",stroke:color,fill:"none","stroke-width":1.5,
      "stroke-dasharray":node.busy ? "none" : "3 2"})
    draw("circle",{cx:x,cy:y,r:2.6,fill:color})
    draw("rect",{x:x-13,y:y+13,width:26,height:18,rx:2.5,fill:node.busy?"#eef5ff":"white",stroke:color,"stroke-width":1.4})
    draw("path",{d:"M"+(x-13)+" "+(y+31)+"l-3 3h32l-3 -3",stroke:color,fill:"none","stroke-width":1.4})
    if (node.busy) draw("circle",{cx:x,cy:y+22,r:3,fill:color})
    const name = node.name.replace(/^Nodo (\d+)$/,"#$1")
    draw("text",{x,y:y+49,fill:color,"text-anchor":"middle","font-size":12.5},name)
  })
  const busy = online.filter(n=>n.busy).length
  const key = element("div")
  key.className = "net-key"
  key.append(element("span",busy+(status==="evaluating" ? " evaluando" : " entrenando")),
             element("span",plural(online.length-busy,"disponible","disponibles")))
  network.append(key)
}

function chart(s) {
  const history = s.history || []
  const last = history.at(-1)
  const target = s.status === "idle" ? ($("target").validity.valid ? $("target").valueAsNumber : 0) : s.target
  const rounds = s.status === "idle" ? Number($("rounds").value) : s.rounds
  const x = r => 29 + 296*r/Math.max(1,rounds || 1)
  const y = n => 148 - n*3.15
  const draw = diagram("chart","0 0 350 178",history.map(d =>
    (d.round ? "Ronda "+d.round : "Base")+" · "+d.correct+" de 40").join(", ") || "Sin evaluaciones")
  for (const n of [0,10,20,30,40]) {
    draw("line",{x1:29,x2:325,y1:y(n),y2:y(n)})
    draw("text",{x:11,y:y(n)+4},n)
  }
  for (let i=0;i<=(rounds||1);i++) draw("text",{x:x(i),y:169},i?"R"+i:"Base")
  if (target) draw("line",{x1:29,x2:325,y1:y(target),y2:y(target),class:"goal"})
  if (history.length) {
    draw("polyline",{points:history.map(p=>x(p.round)+","+y(p.correct)).join(" ")})
    history.forEach(p=>{
      draw("circle",{cx:x(p.round),cy:y(p.correct),r:p===last?5:3.5})
      draw("text",{x:x(p.round),y:y(p.correct)-10,class:"hit"},p.correct)
    })
  } else draw("text",{x:177,y:86,class:"waiting"},"Esperando la primera evaluación")
  $("score").textContent = last ? last.correct+" / "+last.total : "—"
  const note=target ? "Línea verde · Objetivo de "+target+" aciertos" : "Cada punto muestra los aciertos en 40 consultas."
  const prior=last?.next || last?.forecast
  const prediction=prior ? (last.next ? " Próxima ronda estimada en " : " Estimación previa de ")+
    prior.expected+" de 40 según "+prior.seen+" rondas comparables." : ""
  $("score-note").textContent=note+prediction
}

function renderInvite() {
  clearTimeout(expiryTimer)
  const until = state.inviteUntil
  const left = until - Date.now()
  const valid = left > 0
  if (!valid) forgetInvite()
  $("invite").hidden = valid && !!$("invite-code").value
  $("invite").textContent = valid ? "Reemplazar código" : "Generar código de aporte"
  $("revoke").hidden = !valid
  $("expiry").textContent = valid ? "Código vigente hasta las "+formatTime(until)+". Revocarlo o reemplazarlo desconecta a todas las Macs." :
    "Compartí solo el código de aporte, siempre por privado."
  if (valid) expiryTimer = setTimeout(renderInvite,Math.min(left+50, 2147483647))
}

function render(s) {
  const active = running(s)
  const labels = {idle:"Sin iniciar", training:"Entrenando", evaluating:"Evaluando",
    stopped:"Detenido", completed:"Completo"}
  $("status").textContent = s.queued ? "En espera" : labels[s.status]
  $("status").className = active ? "active" : s.status === "completed" ? "complete" : ""
  $("round").textContent = s.status === "idle" ? "Sin rondas" : s.round ? "Ronda "+s.round+" de "+s.rounds : "Modelo base"
  roundProgress(s)
  const reasons = {goal:"Objetivo alcanzado.",limit:"Se completaron las rondas previstas.",stopped:"Se detuvo la corrida."}
  const objective = s.target ? "Meta de "+s.target+" aciertos sobre 40." : "Se van a completar todas las rondas."
  $("info").textContent = active ? (s.queued ? "Esperando que se ofrezca una Mac. " : "")+objective : reasons[s.reason] || ""
  $("team").classList.toggle("needs-mac",!s.nodes.some(n=>n.online) && (s.status==="idle" || s.queued))
  if (s.round && s.passes>1) $("info").textContent += s.mixed ?
    " Un nodo con la versión anterior usa una sola pasada." : " "+s.passes+" pasadas locales por lote."
  $("run-form").hidden = active
  $("stop").hidden = !active
  $("stop").textContent = s.queued ? "Cancelar pedido" : "Detener entrenamiento"
  $("download").hidden = !s.available
  $("replace").hidden = !s.available
  $("download").textContent = "Descargar ajuste LoRA"+(s.bestRound ? " · Ronda "+s.bestRound : "")
  renderAgent(s)
  renderForecast(s)
  renderNodes(s)
  chart(s)
  renderInvite()
}

function schedule() {
  clearTimeout(timer)
  const active = running(state)
  const follow = active || watchUntil > Date.now()
  if (!state || document.hidden || request) return
  if (follow && Date.now() - changedAt < 300000) {
    $("sync").textContent = "Seguimiento activo"
    timer = setTimeout(()=>send("state"), 5000)
  } else $("sync").textContent = follow ? "Seguimiento en pausa" : "Actualizado a las "+formatTime(lastCheck)
}
document.addEventListener("visibilitychange",schedule)

function download(blob) {
  const link = element("a")
  link.href = URL.createObjectURL(blob)
  link.download = "nexo-lora.f32"
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),30000)
}

function busy(value) {
  $("enter").disabled = value
  for (const id of ["refresh","start","stop","invite","download","revoke"]) $(id).disabled = value
}
async function send(op, extra={}) {
  if (!secret || request) return
  const token = generation
  clearTimeout(timer)
  const controller = new AbortController()
  request = controller
  const timeout = setTimeout(()=>controller.abort(),20000)
  busy(true)
  message()
  try {
    const response = await fetch("/api/nexo", {
      method:"POST", mode:"same-origin", credentials:"omit", cache:"no-store", redirect:"error",
      headers:{"Content-Type":"application/json",Authorization:"Bearer "+secret},
      body:JSON.stringify({op,...extra}), signal:controller.signal
    })
    if (token !== generation) return
    if ([401,403,410].includes(response.status)) { leave(); message(denied); return }
    if (!response.ok) throw Error()
    if (op === "download") {
      if (response.headers.get("content-type")?.split(";")[0] !== "application/octet-stream") throw Error()
      const blob = await response.blob()
      if (!blob.size) throw Error()
      if (token === generation) download(blob)
      return
    }
    const data = await response.json()
    if (token !== generation) return
    if (data?.validation === true) throw Error()
    if (op === "invite") {
      if (!invitation.test(data.code) || !(data.expires > Date.now())) throw Error()
      state.inviteUntil = data.expires
      watchUntil = Date.now()+120000
      $("invite-code").value = data.code
      $("issued").hidden = false
      renderInvite()
    } else {
      if (!Array.isArray(data.history) || !Array.isArray(data.nodes)) throw Error()
      if (data.inviteUntil !== state?.inviteUntil) forgetInvite()
      if (op === "revoke") watchUntil = 0
      state = data
      render(data)
      if (!$("access").hidden) {
        $("access").hidden = true
        $("team").hidden = $("logout").hidden = false
        $("team-title").focus()
      }
    }
    lastCheck = Date.now()
    const next = JSON.stringify(state)
    if (next !== signature) changedAt = lastCheck
    signature = next
  } catch {
    if (token !== generation) return
    if (!state) { leave(); message(denied); return }
    message("No se pudo confirmar la operación. Actualizá el estado antes de volver a intentarlo.")
    $("sync").textContent = "Sin actualizar"
  } finally {
    clearTimeout(timeout)
    if (token === generation) {
      request = null
      busy(false)
      if ($("message").hidden) schedule()
    }
  }
}

$("run-form").onsubmit = event => {
  event.preventDefault()
  if (state && !running(state)) send("start",{rounds:Number($("rounds").value),target:$("target").valueAsNumber,optimize:$("optimize").checked})
}
$("run-form").oninput = () => { if (state?.status === "idle") chart(state) }
$("refresh").onclick = () => { changedAt = Date.now(); send("state") }
$("stop").onclick = () => send("stop")
$("invite").onclick = () => send("invite")
$("revoke").onclick = () => send("revoke")
$("download").onclick = () => send("download")
$("copy-invite").onclick = async () => {
  if (!state || state.inviteUntil <= Date.now()) return
  try {
    await navigator.clipboard.writeText($("invite-code").value)
    $("copy-status").textContent = "Copiado. Envialo por privado."
  } catch {
    $("invite-code").type = "text"
    $("invite-code").select()
    $("copy-status").textContent = "Copiá el código seleccionado y compartilo por privado."
  }
}
$("enter").disabled = false
