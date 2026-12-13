"""Publish the real-data dashboard without changing the coordinator's local UI.

The private gateway does not scan a user's repository. The hosted workflow
starts with an authorized JSONL upload and reuses the existing upload protocol,
live engine state, stop/resume operations and prediction renderer.
"""


def _cut(text, start, stop, replacement=""):
    """Refuse to publish a stale transform if upstream section boundaries move."""
    if text.count(start) != 1:
        raise ValueError(f"Expected one production marker {start!r}")
    prefix, body = text.split(start)
    if stop not in body:
        raise ValueError(f"Missing production end marker {stop!r}")
    return prefix + replacement + stop + body.split(stop, 1)[1]


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one production marker {old!r}")
    return text.replace(old, new)


def _html(text):
    text = _cut(text, '    <section id="comunidad"', '                <label for="upload-train">',
                """    <section id="producto" hidden>
      <div class="intro">
        <div><h1>Entrenar con tus datos</h1><p>Importá consultas de soporte etiquetadas para ajustar Qwen.</p></div>
        <a class="btn" href="#entrenamiento">Ver nodos</a>
      </div>
      <p id="product-legacy" class="muted">Este coordinador no admite la importación de archivos.</p>
      <div id="flow" hidden>
        <div id="flow-alert" role="alert" hidden></div>
        <div id="flow-notice" role="status" hidden></div>
        <div data-screen="train">
          <div class="flow-grid">
            <section class="panel pad">
              <h2>Archivos JSONL</h2>
              <div id="upload-fields">
                <p class="footnote">Usá archivos distintos, con un objeto por línea. Incluí los campos
                <code>text</code> y <code>label</code>. Las etiquetas son envios, pagos, devoluciones y cuenta.</p>
                <label for="provenance">Origen de los datos</label><input id="provenance" maxlength="80" required>
""")
    text = _cut(text, '                <label class="consent">', '            <section class="panel pad" aria-labelledby="run-title">',
                """                <label class="consent"><input type="checkbox" id="data-consent">Tengo permiso para procesar estos datos y compartirlos con los nodos conectados.</label>
              </div>
              <label for="engine">Motor de entrenamiento</label>
              <select id="engine"><option value="auto">Automático</option><option value="fedavg">FedAvg · Por datos</option><option value="pipeline" disabled>Pipeline · Por capas</option></select>
              <label for="rounds">Rondas</label>
              <input id="rounds" type="number" min="1" max="12" step="1" value="8" required>
              <div class="actions run-actions">
                <button class="primary" id="flow-play" disabled><i data-icon="Play"></i>Entrenar</button>
                <button class="btn" id="flow-stop" hidden>Detener</button>
                <button class="btn" id="flow-resume" hidden>Reanudar</button>
              </div>
            </section>
""")
    text = _cut(text, '              <details class="test-costs">', '    <section id="entrenamiento"',
                """              <button id="validate" class="primary wide" disabled>Evaluar con el archivo de prueba</button>
              <div id="audit-results" role="status"></div>
            </section>
          </div>
          <details class="panel pad" id="estimate"><summary>Consumo mensual</summary>
            <form id="telemetry-form">
              <label for="telemetry-file">Importar mediciones en JSON</label>
              <input type="file" id="telemetry-file" accept=".json">
              <label for="telemetry">Mediciones de la API</label><textarea rows="5" id="telemetry" spellcheck="false" required></textarea>
              <label class="consent"><input type="checkbox" required id="metrics-consent">Tengo permiso para procesar estas mediciones.</label>
              <button class="btn">Ver consumo</button>
            </form>
            <div id="estimate-results" role="status"></div>
          </details>
        </div>
      </div>
    </section>
""")
    for old, new in (("Training</label>", "Entrenamiento</label>"),
                     ("Calibration</label>", "Calibración</label>"),
                     ("Final test</label>", "Prueba final</label>"),
                     ("Training run</h2>", "Estado del entrenamiento</h2>"),
                     ("Me cobraron el pedido por duplicado, ¿pueden revisar el débito?", ""),
                     ('<div class="choices" id="examples"></div>', ""),
                     ("Ilustración de la red", "Sin ubicaciones informadas"),
                     ("Illustration of a network connecting nodes around the world", "Ubicación de los nodos"),
                     ("Ejemplos</th>", "Mensajes</th>")):
        text = _once(text, old, new)
    return _cut(text, '    <section id="costos"', '    <footer>')


def _app(text):
    text = _cut(text, 'import {setupCommunity', 'import {updateBoard')
    text = _cut(text, '    const count = online(state).length', 'async function command(',
                '    location.hash = "#producto"\n  }\n}\n')
    text = _cut(text, "const examples={", "function clearPrediction()",
                """function markExample() {
  text("#char-count",$("#message").value.length+" / "+$("#message").maxLength)
}
""")
    text = _cut(text, 'const money = new Intl.NumberFormat', '\nrefresh()')
    for line in ('setupCommunity()', '  updateCommunity(s)', '  simulate()',
                 '  latestScores = s.available_scores?.length ? s.available_scores : undefined'):
        text = _once(text, line + "\n", "")
    text = _once(text, 'state.task_id ? "La evaluación usa mensajes separados del entrenamiento." : "Se reservan 40 mensajes para evaluar el modelo."',
                 'state.task_id ? "La evaluación usa mensajes separados del entrenamiento." : "Importá tus archivos para entrenar."')
    text = _once(text, "if (!m || !connected)", "if (!m || m.local || !connected)")
    text = _once(text, 'function render(s) {', '''function render(s) {
  // Built-in training has no task ID. Do not populate a new screen with its
  // corpus, history or previous adapter. Keep the live worker list and stop control.
  if (!s.task_id) s = {...s, status:active(s) ? s.status : "idle", run:null,
    history:[], samples:0, checkpoint:null, round:0, rounds:0,
    elapsed:null, available:false, available_run:null, candidate_run:null,
    workers:(s.workers||[]).map(w=>({...w,samples:0,seconds:null,loss:null}))}''')
    text = _once(text, '  $("#configure").disabled=!active(s)&&!online(s).length',
                 '  $("#configure").disabled=!active(s)&&!s.capabilities?.product')
    text = _once(text, '  $("#download").hidden=$("#try-model").hidden=!s.available || active(s)',
                 '''  $("#try-model").hidden=active(s)
  $("#download").hidden=!s.available || active(s) || s.available_run!==s.run''')
    text = _once(text, '  const phase = {', '''  if(!s.task_id && !active(s)) {
    text("#mapfoot","Importá tus datos para iniciar el entrenamiento.")
    return
  }
  const phase = {''')
    text = _once(text, '  text("#nodeSummary",numero(s.samples,0)', '  text("#nodeSummary",!s.task_id ? "" : numero(s.samples,0)')
    # A newly trained candidate may not be promoted. Pin the precise run for
    # prediction without promoting anything or showing a previous adapter.
    text = _once(text, 'if(prediction && prediction.available_run!==s.available_run)',
                 'if(prediction && prediction.available_run!==predictionRun(s))')
    text = _once(text, '$("#predict").onsubmit=async e=>{', '''function predictionRun(s) {
  if(!s?.task_id || !s.run || s.status!=="completed") return null
  return [s.candidate_run,s.available_run].includes(s.run) ? s.run : null
}
$("#predict").onsubmit=async e=>{''')
    text = _once(text, 'const result=await api("predict",{text:query})', '''const run=predictionRun(state)
    const selector=run ? {task_id:state.task_id,candidate_run:run} : {}
    const result=await api("predict",{text:query,...selector})
    if(run!==predictionRun(state)) return
    if(!run || result.available_run!==run) {result.tuned=null; result.available_run=null}''')
    text = _once(text, "Ejemplos procesados", "Mensajes procesados")
    return text.replace("ejemplos", "mensajes").replace("latestScores, ", "").replace("markExample", "updateCount")


def _product(text):
    text = _cut(text, 'import {showReview', 'const $ =', 'import {showReview, setupTelemetry} from "./review.js"\n')
    text = _cut(text, 'let strategy', 'const engineURL', '''let actual = "fedavg"
const engine = () => $("#engine").value === "auto" ? actual : $("#engine").value
''')
    text = _cut(text, 'let caps =', 'function announce(', '''let caps = {}, main, current, pending = false, isOnline = false, pipelinePoll = false
let revision = 0, report
''')
    text = _cut(text, 'function show(step)', 'async function run(')
    text = _cut(text, '      // A POST', '  } finally {', '''      try {
        const status = await request(engineURL()+"state")
        if(engine() === "fedavg") main = status
        display(status)
      } catch { disconnected() }
    }
''')
    text = _cut(text, 'function buttons()', 'function display(s)', '''function buttons() {
  const ready = isOnline && !!current && !pending
  const busy = active(current || {}) || active(main || {})
  const resume = current?.task_id && current?.checkpoint?.resumable && caps.resume
  const files = all("#upload-fields input[type=file]")
  const consent = $("#data-consent").checked && $("#provenance").value.trim()
  const valid = consent && files.length===3 && files.every(field=>field.files[0]?.size)
  const matched = current?.task_id && report?.task_id === current.task_id &&
    report.run === current.run && report.engine === engine()
  const selected = $("#engine").value
  const hasWorker = (main?.workers || []).some(w=>w.status!=="offline" && w.enabled!==false)
  const canRun = selected==="auto" ? hasWorker || caps.pipeline : selected==="pipeline" ? caps.pipeline : hasWorker
  $("#flow-play").disabled = !ready || busy || !valid || !canRun || !$("#rounds").checkValidity()
  $("#flow-play").hidden = active(current || {})
  $("#flow-stop").hidden = !active(current || {})
  $("#flow-stop").disabled = !ready
  $("#flow-resume").hidden = !resume || busy
  $("#flow-resume").disabled = !ready
  $("#engine").disabled = pending || active(current || {})
  $("#engine option[value=pipeline]").disabled = !caps.pipeline
  for (const input of all("#upload-fields input, #rounds, #telemetry-form button")) input.disabled = pending
  $("#validate").disabled = !ready || busy || !current.task_id || !current.run ||
    current.status !== "completed" || matched
  if (!matched) $("#audit-results").replaceChildren()
}

''')
    text = _once(text, '  strategy?.update(s)', '''  if(!s.task_id && !active(s)) {
    $("#run-state").textContent = "En espera"
    $("#run-view").textContent = "Cargá los archivos y confirmá que tenés permiso para usarlos."
    buttons()
    return
  }''')
    text = _cut(text, 'async function restoreReview()', 'async function pipelineState()')
    text = _cut(text, 'function candidates(result)', 'const product =')
    text = _once(text, '  if($("#data-kind").value === "demo") return product("tasks/demo",{})\n', '')
    text = _cut(text, 'function accept(reportData)', '  $("#engine").onchange =', '''export function setupProduct() {
  for (const field of all("#upload-fields input, #rounds")) {
    field.oninput = () => {
      if(field.id!=="data-consent" && field.id!=="rounds") $("#data-consent").checked = false
      buttons()
    }
  }
''')
    text = _cut(text, '    const task = await dataset()', '  $("#flow-stop").onclick', '''    const rounds = $("#rounds").valueAsNumber
    if(!$("#rounds").checkValidity()) throw Error("Elegí entre 1 y 12 rondas.")
    const task = await dataset()
    if(task?.source!=="upload" || !/^[a-f0-9]{32}$/.test(task.task_id)) throw Error("No se confirmó la importación.")
    const body = {rounds,task_id:task.task_id}
    let state
    if($("#engine").value === "auto") {
      const result = await product("play",body)
      actual = result.plan.engine
      state = result.state
    } else {
      state = await request(engineURL()+"start",body)
    }
    if(state.task_id!==task.task_id) throw Error("Cambió el conjunto de datos.")
    display(state)
  })
''')
    text = _cut(text, '    const costs = {}', '  window.addEventListener("hashchange"', '''    const {task_id,run} = current
    if(!task_id || !run) throw Error("Elegí un entrenamiento terminado.")
    const result = await product("evaluate",{task_id,engine:engine(),run})
    if(result.task_id!==task_id || result.run!==run || result.engine!==engine())
      throw Error("La evaluación corresponde a otra sesión.")
    report = result
    showReview(report)
  })
  setupTelemetry(product,run)
''')
    for line in ('  reviewKnown = false', '  restoreReview()', '    strategy?.update(current,true)'):
        text = _once(text, line+"\n", "")
    text = _once(text, 'Validating data and starting training…', 'Validando los datos e iniciando el entrenamiento…')
    return _once(text, 'Calibrating the threshold and running the final test…', 'Evaluando el modelo con tus datos…')


def _review(text):
    # The legacy evaluation API also returns an artificial provider benchmark.
    # Only show the base model and the fine-tuned model's locally answered subset.
    text = _cut(text, 'const engines =', 'const row =')
    text = _cut(text, 'export function showReview', 'export function setupTelemetry', '''export function showReview(report) {
  const {base,tuned} = report.metrics
  $("audit-results").innerHTML = '<h3>Evaluación local</h3>'+table(
    ["Modelo", "Cobertura", "Aciertos sobre lo respondido"],
    [["Qwen base", percentage(base.coverage), percentage(base.accuracy)],
     ["Qwen ajustado", percentage(tuned.coverage), percentage(tuned.local_accuracy)]])+
    '<p class="footnote">El modelo ajustado responde si supera el umbral de '+esc(pct(report.threshold))+
    '. La precisión excluye las consultas que quedaron por debajo del umbral.</p>'
}

''')
    text = _cut(text, '  $("telemetry-demo").onclick', '  $("telemetry-file").onchange')
    text = _cut(text, '      const call = getCandidate()', '      $("estimate-results").innerHTML',
                '''      if(!$("metrics-consent").checked) throw Error("Confirmá que podés usar estas mediciones.")
      const {measured:m} = await post("estimate",{...data,authorized:true,call_id:data.call_id || data.source})
''')
    text = _cut(text, "])+\n        '<h3>Monthly projection", "\n    })", "])")
    text = _once(text, 'function setupTelemetry(post,run,getCandidate)', 'function setupTelemetry(post,run)')
    return _cut(text, 'const price =', 'const row =')


def prepare(name, source):
    """Apply to the gateway-transformed web files before writing the public bundle."""
    if name == "index.html":
        return _html(source)
    if name == "app.js":
        return _app(source)
    if name == "product.js":
        return _product(source)
    if name == "review.js":
        return _review(source)
    if name == "report.js":
        return source.replace(" ejemplo", " mensaje")
    if name == "forecast.js":
        # Keep individual rounds from actual runs, without autoplay or replay.
        source = _cut(source, "function stop() {", "plot.onclick =")
        source = _once(source, '<button id="wm-replay" type="button"></button>', "")
        source = _once(source, 'const play = byId("wm-replay")', "")
        source = _once(source, "  play.hidden = n < 2", "")
        return source.replace("stop(); ", "").replace("  stop()\n", "").replace(", clock,", ",")
    if name in ("community.js", "strategy.js"):
        # These local-only modules start the built-in training task or scenarios.
        return "export {}\n"
    if name == "contribute.js":
        return source.replace("ejemplos", "datos")
    if name == "board.js":
        return source.replace("Ilustración de la red", "Sin ubicaciones informadas").replace(
            "Illustration of a network connecting nodes around the world", "Ubicación de los nodos")
    if name == "globe.js":
        # A blank map should remain blank until at least one location is known.
        source = _cut(source, "const buenosAires =", "function circle(")
        source = _cut(source, "function illustration(", "function paintLocations(")
        source = _cut(source, "    } else if (!turn && !motion.matches)", "    // Full frame", "    }\n")
        source = _once(source, "        if (!points.length) illustration(base)\n", "")
        return _once(source, "(!points.length || points.some(p=>p.training))", "points.some(p=>p.training)")
    return source
