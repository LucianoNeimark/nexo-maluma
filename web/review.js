import {esc, num, pct} from "./report.js"

const $ = id => document.getElementById(id)
const percentage = x => x == null ? "—" : pct(x)
const price = x => x == null ? "Sin medir" : "USD "+num(x,6)
const engines = {pipeline:"Por capas",fedavg:"FedAvg"}
const policies = {off:"Proveedor original",shadow:"Sombra · responde el original",active:"Nexo activo"}
const flowLabels = {local:"Nexo",fallback:"Derivación al original",original:"Original",shadow:"Sombra"}
const row = cells => "<tr>"+cells.map(s=>"<td>"+esc(s)+"</td>").join("")+"</tr>"
const table = (columns, rows) => '<div class="audit-scroll"><table><thead><tr>'+
  columns.map(s=>"<th>"+esc(s)+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row).join("")+"</tbody></table></div>"

export function showReview(r) {
  const {gate,metrics,threshold,calibration} = r
  const ids = ["original","base","tuned"]
  const titles = ["Proveedor simulado","Qwen base","Ajustado + respaldo"]
  $("gate").className = "pill "+(r.passed?"ready":"failed")
  $("gate").textContent = r.passed ? "Apto para el ejemplo" : "Activación bloqueada"
  $("evaluation-note").textContent = engines[r.engine]+" · "+r.run.slice(0,10)+" · Umbral "+
    pct(threshold)+" calibrado con "+calibration.samples+" ejemplos. Prueba final sobre "+metrics.tuned.samples+" mensajes distintos."
  const overview = ids.map((id,i)=>{
    const m = metrics[id]
    return [titles[i],m.samples ? m.correct+"/"+m.samples : "—",percentage(m.accuracy),
      percentage(m.coverage),m.p95_ms==null ? "—" : num(m.p95_ms,2)+" ms",price(m.cost_per_correct_usd)]
  })
  const classes = Object.keys(metrics.original.by_class).map(k=>[k,...ids.map(id=>percentage(metrics[id].by_class[k]?.accuracy))])
  $("audit-results").innerHTML =
    table(["Ruta","Aciertos","Exactitud","Cobertura local","Latencia p95","USD / acierto"],overview)+
    '<p class="footnote">El p95 de la base incluye la llamada a /predict completa. El proveedor simulado no genera cargos y su latencia no representa a la API real.</p>'+
    '<h3>Exactitud por categoría</h3>'+table(["Categoría",...titles],classes)+
    '<p class="muted">Mínimos definidos antes de la prueba · '+pct(gate.min_accuracy)+' global, '+
    pct(gate.min_class_accuracy)+' por clase, '+percentage(gate.min_local_accuracy)+' en respuestas locales y '+
    pct(gate.min_coverage)+' de cobertura. Máximo '+num(gate.max_p95_ms)+' ms en p95.</p>'+
    r.reasons.map(reason=>'<p class="run-fault">'+esc(reason)+'</p>').join("")
  $("change-diff").textContent = r.diff
  $("change-pr").textContent = r.pr_text
  $("mode-live").textContent = policies[r.mode]+(r.mode==="active"?" · "+r.percent+"%":"")
  $("resolve-result").textContent = ""
  $("rollout-help").textContent = r.passed ?
    "Ante baja confianza, otra versión, un error o un tiempo de espera agotado, responde el original." :
    "Activación bloqueada. Podés comparar en sombra sin cambiar la respuesta."
}

export function setupReview(post,run,get,accept) {
  function switchMode(mode) {
    run("Aplicando la política en la copia local…",async()=>{
      const report = get()
      const percent = mode==="active" ? $("rollout").valueAsNumber : 0
      const result = await post("replacement",{mode,percent,run:report.run})
      accept({...report,...result})
    })
  }
  $("shadow").onclick = ()=>switchMode("shadow")
  $("rollback").onclick = ()=>switchMode("off")
  $("activate").onclick = ()=>switchMode("active")
  $("rollout").oninput = ()=>$("rollout-value").textContent = $("rollout").value+"%"
  $("resolve").onsubmit = e=>{
    e.preventDefault()
    run("Probando el enrutamiento…",async()=>{
      const r = await post("resolve",{text:$("try-text").value.trim()})
      $("resolve-result").textContent = [flowLabels[r.route],r.label,
        r.shadow_label ? "Nexo habría elegido "+r.shadow_label : "",r.reason,
        num(r.latency_ms,2)+" ms"].filter(Boolean).join(" · ")
    })
  }
}

export function setupTelemetry(post,run,getCandidate) {
  const input = $("telemetry")
  const reset = ()=>{ $("metrics-consent").checked=false; $("estimate-results").replaceChildren() }
  input.oninput = reset
  $("telemetry-demo").onclick = ()=>{
    reset()
    input.value=JSON.stringify({source:"ejemplo-hipotetico",calls:1000000,
      input_tokens:73650000,cached_tokens:0,output_tokens:1000000,input_per_m:1,output_per_m:4,
      latency_p95_ms:800,errors:20000,local_share:.9,inference_usd:5,operations_usd:10,
      training_usd:12,amortization_months:6,corrections_usd:3,projected_errors:30000},null,2)
  }
  $("telemetry-file").onchange = async e=>{
    reset()
    const file = e.target.files[0]
    if(file) input.value = file.size <= 8192 ? await file.text() : ""
    if(file?.size > 8192) $("estimate-results").textContent = "El agregado mensual debe ocupar menos de 8192 bytes."
  }
  $("telemetry-form").onsubmit = e=>{
    e.preventDefault()
    run("Calculando costos…",async()=>{
      let data
      try { data=JSON.parse(input.value) } catch { throw Error("Revisá el formato JSON.") }
      const call = getCandidate()
      const r = await post("estimate",{...data,authorized:$("metrics-consent").checked,call_id:call.id})
      const p=r.projection, m=r.measured
      $("estimate-results").innerHTML = '<h3>Datos informados · '+esc(m.source)+'</h3>'+
        table(["Llamadas","Entrada","Caché","Salida","Errores","p95 (ms)"],[
          [m.calls,m.input_tokens,m.cached_tokens,m.output_tokens,m.errors,m.latency_p95_ms].map(x=>x==null?"—":num(x,2))])+
        '<h3>Proyección mensual</h3>'+
        table(["Proveedor actual","Proveedor residual","Costo proyectado","Ahorro neto"],[
          [p.baseline_usd,p.residual_usd,p.projected_usd,p.net_savings_usd].map(x=>x==null?"Sin medir":"USD "+num(x,2))])+
        '<p>Costo por resolución correcta · '+price(p.baseline_per_correct_usd)+' → '+price(p.projected_per_correct_usd)+'</p>'+
        (r.missing.length ? '<p class="run-fault">Falta medir '+esc(r.missing.join(", "))+'</p>':"")+
        '<p class="footnote">'+esc(r.assumptions.join(" "))+'</p>'
    })
  }
}
