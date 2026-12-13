import {esc, num, pct} from "./report.js"

const $ = id => document.getElementById(id)
const percentage = x => x == null ? "—" : pct(x)
const price = (x, digits=6) => x == null ? "Not measured" : x.toLocaleString("en-US", {
  style:"currency", currency:"USD", currencyDisplay:"code", maximumFractionDigits:digits
})
const engines = {pipeline:"Pipeline",fedavg:"FedAvg"}
const policies = {off:"Original provider",shadow:"Shadow mode · original provider responds",active:"Nexo active"}
const flowLabels = {local:"Nexo",fallback:"Fallback to original provider",original:"Original",shadow:"Shadow mode"}
const row = cells => "<tr>"+cells.map(s=>"<td>"+esc(s)+"</td>").join("")+"</tr>"
const table = (columns, rows) => '<div class="audit-scroll"><table><thead><tr>'+
  columns.map(s=>"<th>"+esc(s)+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row).join("")+"</tbody></table></div>"

export function showReview(r, status) {
  $("resolve-result").textContent = ""
  const percent = r?.mode === "active" ? r.percent : 10
  $("rollout").value = percent
  $("rollout-value").textContent = percent+"%"
  const policy = r ? policies[r.mode]+(r.mode==="active"?" · "+r.percent+"%":"") : ""
  if(status !== "current") {
    for(const id of ["gate", "evaluation-note", "audit-results", "change-diff", "change-pr"])
      $(id).replaceChildren()
    $("mode-live").textContent = status === "unknown" ? "Local copy status unconfirmed" :
      r ? "Different selection · "+engines[r.engine]+" · "+r.run.slice(0,10)+" · "+policy : ""
    $("rollout-help").textContent = "You can only roll back the previous copy. Validate the new run before activating it."
    return
  }
  const {gate,metrics,threshold,calibration} = r
  const ids = ["original","base","tuned"]
  const titles = ["Simulated provider","Base Qwen","Fine-tuned + fallback"]
  $("gate").className = "pill "+(r.passed?"ready":"failed")
  $("gate").textContent = r.passed ? "Approved for the sample" : "Activation blocked"
  $("evaluation-note").textContent = engines[r.engine]+" · "+r.run.slice(0,10)+" · Threshold "+
    pct(threshold)+" calibrated on "+num(calibration.samples)+" examples. Final test on "+num(metrics.tuned.samples)+" separate messages."
  const overview = ids.map((id,i)=>{
    const m = metrics[id]
    return [titles[i],m.samples ? num(m.correct)+"/"+num(m.samples) : "—",percentage(m.accuracy),
      percentage(m.coverage),m.p95_ms==null ? "—" : num(m.p95_ms,2)+" ms",price(m.cost_per_correct_usd)]
  })
  const classes = Object.keys(metrics.original.by_class).map(k=>[k,...ids.map(id=>percentage(metrics[id].by_class[k]?.accuracy))])
  $("audit-results").innerHTML =
    table(["Route","Correct","Accuracy","Local coverage","p95 latency","USD per correct answer"],overview)+
    '<p class="footnote">Base model p95 includes the full /predict request. The simulated provider is free. Its latency doesn’t reflect real API performance.</p>'+
    '<h3>Accuracy by category</h3>'+table(["Category",...titles],classes)+
    '<p class="muted">Minimums set before testing · '+pct(gate.min_accuracy)+' overall accuracy, '+
    pct(gate.min_class_accuracy)+' accuracy per class, '+percentage(gate.min_local_accuracy)+' local accuracy and '+
    pct(gate.min_coverage)+' local coverage. Maximum p95 latency of '+num(gate.max_p95_ms)+' ms.</p>'+
    r.reasons.map(reason=>'<p class="run-fault">'+esc(reason)+'</p>').join("")
  $("change-diff").textContent = r.diff
  $("change-pr").textContent = r.pr_text
  $("mode-live").textContent = policy
  $("rollout-help").textContent = r.passed ?
    "The original provider handles low-confidence requests, version mismatches, errors and timeouts." :
    "Activation blocked. Use shadow mode to compare results while the original provider continues to respond."
}

export function setupReview(post,run,get,accept) {
  function switchMode(mode) {
    run("Applying the routing policy to the local copy…",async()=>{
      const report = get()
      const percent = mode==="active" ? $("rollout").valueAsNumber : 0
      const result = await post("replacement",{mode,percent,run:report.run})
      accept(result)
    })
  }
  $("shadow").onclick = ()=>switchMode("shadow")
  $("rollback").onclick = ()=>switchMode("off")
  $("activate").onclick = ()=>switchMode("active")
  $("rollout").oninput = ()=>$("rollout-value").textContent = $("rollout").value+"%"
  $("resolve").onsubmit = e=>{
    e.preventDefault()
    run("Testing routing…",async()=>{
      const r = await post("resolve",{text:$("try-text").value.trim()})
      if(r.run !== get()?.run || r.engine !== get()?.engine || r.mode !== get()?.mode || r.percent !== get()?.percent) {
        throw Object.assign(Error("The routing policy changed. Check the version before continuing."), {status:409})
      }
      $("resolve-result").textContent = [flowLabels[r.route],r.label,
        r.shadow_label ? "Nexo would have chosen "+r.shadow_label : "",r.reason,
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
    if(file?.size > 8192) $("estimate-results").textContent = "The monthly summary can be up to 8,192 bytes."
  }
  $("telemetry-form").onsubmit = e=>{
    e.preventDefault()
    run("Calculating costs…",async()=>{
      let data
      try { data=JSON.parse(input.value) } catch { throw Error("Check the JSON format.") }
      const call = getCandidate()
      const r = await post("estimate",{...data,authorized:$("metrics-consent").checked,call_id:call.id})
      const p=r.projection, m=r.measured
      $("estimate-results").innerHTML = '<h3>Reported data · '+esc(m.source)+'</h3>'+
        table(["Calls","Input tokens","Cached tokens","Output tokens","Errors","p95 (ms)"],[
          [m.calls,m.input_tokens,m.cached_tokens,m.output_tokens,m.errors,m.latency_p95_ms].map(x=>x==null?"—":num(x,2))])+
        '<h3>Monthly projection</h3>'+
        table(["Current provider cost","Remaining provider cost","Projected total","Net savings"],[
          [p.baseline_usd,p.residual_usd,p.projected_usd,p.net_savings_usd].map(x=>price(x,2))])+
        '<p>Cost per correct answer · '+price(p.baseline_per_correct_usd)+' → '+price(p.projected_per_correct_usd)+'</p>'+
        (r.missing.length ? '<p class="run-fault">Missing measurements · '+esc(r.missing.join(", "))+'</p>':"")+
        '<p class="footnote">'+esc(r.assumptions.join(" "))+'</p>'
    })
  }
}
