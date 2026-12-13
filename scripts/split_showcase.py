"""Presentación HTML sin red de la ejecución sintética de scripts.split_demo."""
import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path
from string import Template

# Only the synthetic question, public guide and controls in the Kora demo.
FIXTURE = "e183be53d6b93fd11d4a847cc647354bb62ce2613864c1298105cd430431b3b1"

# Synthetic run kora-bandeja-real. Only include presentation fields.
RECORDED = {'evidence': {'cold_ms': 3361,
              'concepts': {'Contenido': True, 'Solicitar revisión': True},
              'controls': [{'action': 'handoff', 'question': 'Quiero hablar con un asesor'},
                           {'action': 'no_reply', 'question': 'Muchas gracias'}],
              'delivered': False,
              'draft': 'Abrí la sección Contenido de Kora. Elegí el video y tocá Solicitar revisión.',
              'external_calls': 0,
              'guide': {'audience': 'CREATOR',
                        'content': 'Abrí la sección Contenido de Kora. Elegí el video y tocá Solicitar '
                                   'revisión.',
                        'slug': 'revision',
                        'title': 'Revisión de videos'},
              'inference_ms': 1567,
              'input_sha256': '75d35a2b24a80cafc6275fa0a82378ea5924ddb2d9210e5329e5debb55068474',
              'model': 'mlx-community/Qwen3-4B-Instruct-2507-4bit',
              'question': '¿Cómo solicito la revisión de un video?'},
 'scan': {'files': 2,
          'sha': '0b17595b59c296fb9866e13c99e0a71b8ac9ba53',
          'candidates': [{'path': 'kapso/drafts.py',
                          'line': 14,
                          'model': 'claude-opus-4-1-20250805',
                          'evidence': 'anthropic.messages.create'}]},
 'scan_ms': 182,
 'synthetic': True}

JS = """
const pages = Array.from(document.querySelectorAll('section'));
const tabs = Array.from(document.querySelectorAll('nav button'));
const prev = document.querySelector('#prev'), next = document.querySelector('#next');
let position = 0;
function show(i) {
  position = Math.max(0, Math.min(i, pages.length - 1));
  pages.forEach((page, j) => {
    page.hidden = position !== j;
    tabs[j].setAttribute('aria-current', position === j ? 'step' : 'false');
  });
  prev.disabled = position === 0;
  next.textContent = position === pages.length - 1 ? 'Volver al inicio ↺' : 'Siguiente →';
  document.querySelector('#count').textContent = '0' + (position + 1) + ' / 0' + pages.length;
  window.scrollTo(0, 0);
}
tabs.forEach((tab,i) => tab.onclick = () => show(i));
prev.onclick = () => show(position - 1);
next.onclick = () => show((position + 1) % pages.length);
document.addEventListener('keydown', e => {
  if (e.altKey || e.metaKey || e.ctrlKey) return;
  const choices = {ArrowLeft:position-1, ArrowRight:position+1, Home:0, End:pages.length-1};
  if (/^[1-9]$/.test(e.key) && +e.key <= pages.length) { e.preventDefault(); show(+e.key - 1); }
  if (Object.hasOwn(choices, e.key)) { e.preventDefault(); show(choices[e.key]); }
});
show(0);
"""

# Physical synthetic trial on the 14B draft engine, independent of the 4B replay.
PHYSICAL = """<section hidden><div><div class="meta">Ensayo de capacidad · Qwen2.5 14B BF16</div>
<h1>48 capas en <em>tres Mac.</em></h1>
<p>Los pesos completos ocupan 27,51 GiB. La primera Mac tiene 24 GiB de memoria y procesa sus capas en grupos de seis.</p>
<small>El ajuste terminó. La prueba de generación con 14B quedó incompleta.</small>
<div class="stat"><div><strong>10 / 10</strong>entradas aceptadas</div><div><strong>24 / 24</strong>pasos de ajuste</div></div></div>
<article><div class="row"><div class="meta">Tres equipos físicos</div><span class="tag">Checkpoint verificado</span></div>
<div class="track" aria-label="Reparto de capas"><b>A · 27</b><b>B</b><b>C · 17</b></div>
<div class="row"><small>A · 0–26</small><small>B · 27–30</small><small>C · 31–47</small></div>
<div class="rule"><strong>A y B procesaron las entradas</strong><p>El coordinador recibió 8 ejemplos para entrenamiento y 2 de validación. Entre el primero y el último pasaron 4 min 34 s.</p></div>
<div class="rule"><strong>C ajustó el adaptador LoRA</strong><p>El ajuste con datos ficticios llevó 7 min 31,7 s. Cambiaron 16 tensores LoRA. El coordinador verificó el adaptador antes de pasar a inferencia.</p></div>
</article></section>"""

HANDOFF = """<section hidden><div><div class="meta">Qwen2.5 14B · Resultado del ajuste</div>
<h1>La empresa <em>conserva el ajuste.</em></h1>
<p>El adaptador guarda lo aprendido en las cuatro últimas capas. El equipo puede elegir dónde ejecutarlo y conservar una copia privada.</p>
<div class="stat"><div><strong>16 / 16</strong>tensores verificados</div><div><strong>2</strong>formatos de entrega</div></div></div>
<article><div class="row"><div class="meta">Entrega privada</div><span class="tag">LoRA · 44–47</span></div>
<blockquote>Un adaptador para la misma base de Qwen.</blockquote>
<div class="panel"><div class="meta">MLX &nbsp; + &nbsp; PEFT</div><p>Se verificaron ambas copias del ajuste. El equipo guardó el ZIP de MLX y las huellas de los archivos.</p></div>
<div class="rule"><strong>Para ejecutarlo</strong><p>Se necesitan la revisión exacta del modelo base y su tokenizer. El modelo base se obtiene por separado. Falta probar la inferencia en PEFT.</p></div>
<div class="rule"><small>Adaptador · 3e91957cdf35 &nbsp; / &nbsp; Base · cf98f3b3bbb4</small></div></article></section>"""

# Coordinator receipt for synthetic, teacher-forced continuations only.
EVALUATION = dict(cases=9, tokens=109, base=25, tuned=55, loss=("8,1546", "2,0104"),
                  choices=(9, 9))


def _comparison():
    v = EVALUATION
    cases, tokens = v["cases"], v["tokens"]
    qualifier = "Parcial · " if cases < 16 else ""
    bars = []
    for key, label in (("base", "Base"), ("tuned", "Con LoRA")):
        rate = 100 * v[key] / tokens
        pct = f"{rate:.1f}".replace(".", ",")
        bars.append(f'<div class="row"><strong>{label}</strong><span>{v[key]} / {tokens} &nbsp; '
                    f'<strong>{pct} %</strong></span></div><div class="meter">'
                    f'<span class="{key}" style="width:{rate:.4f}%"></span></div>')
    return f"""<section hidden><div><div class="meta">{qualifier}14B · {cases} de 16 consultas sintéticas</div>
<h1>¿Qué cambió <em>con el ajuste?</em></h1>
<p>El modelo recibió el comienzo correcto de cada respuesta. Medimos cuántas veces su primera opción coincidió con el siguiente token de referencia.</p>
<small>Esta prueba no evalúa respuestas libres ni compara con Opus.</small></div>
<article><div class="meta">Aciertos en el token siguiente</div>
<div class="results">{''.join(bars)}</div>
<div class="rule"><strong>Pérdida media por token</strong><p>De {v['loss'][0]} a {v['loss'][1]}. Un valor menor indica que el modelo asignó más probabilidad al texto esperado en promedio.</p></div>
<div class="rule"><strong>Elección entre dos palabras</strong><p>Base {v['choices'][0]}/{cases} &nbsp; · &nbsp; Con LoRA {v['choices'][1]}/{cases}</p></div></article></section>"""


PAGE = Template("""<!doctype html>
<html lang="es-AR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-$script_hash'; base-uri 'none'; form-action 'none'">
<title>Kora · Bandeja de creadores | Nexo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101a20;color:#f8f8ef;font:clamp(16px,1.35vw,24px)/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1800px;min-height:100svh;padding:0 5vw;margin:auto;display:flex;flex-direction:column}
header,footer,nav,.brand,.row,.actions{display:flex;align-items:center;gap:1em}
header,footer,.row{justify-content:space-between}
header,footer{padding:clamp(18px,3vh,40px) 0;border-bottom:1px solid #3d474c}
.brand{gap:.55em;font-weight:750;font-size:1.2em;letter-spacing:-.04em}
svg{width:1.4em;height:1.4em;flex:none}
.brand span{color:#b8cacc;font-weight:400;border-left:1px solid #576469;padding-left:.65em}
nav{gap:.25em;flex-wrap:wrap}button{background:transparent;border:0;color:#c7d2d5;font:inherit;font-weight:600;font-size:.88em;padding:.7em 1em;border-radius:10px;cursor:pointer}
button:hover{background:#304149}button:focus-visible{outline:3px solid #f8ce69;outline-offset:4px}
button[aria-current=step]{background:#2b4641;color:#a7f1cc}button:disabled{opacity:.4;cursor:default}
small,.meta,code,#count{font-family:ui-monospace,Menlo,monospace;font-size:.78em}
.meta{letter-spacing:.1em;text-transform:uppercase;font-weight:650;color:#a7f1cc}
main>div{flex:1;display:grid;align-items:center;padding:4vh 0}
section{display:grid;align-items:center;grid-template-columns:42fr 58fr;gap:5vw}
section[hidden]{display:none}h1{font-size:clamp(40px,min(4.8vw,8.6vh),88px);line-height:1.03;letter-spacing:-.05em;margin:.34em 0}
p{margin:.6em 0;color:#bfd0d4;font-size:1.06em}h1 em{font-style:normal;color:#a7f1cc}
article{background:#f7f7f0;color:#172931;border-radius:24px;padding:clamp(22px,2.6vw,48px);box-shadow:0 20px 60px #0003}
article .meta{color:#276750}article p{color:#445961;font-size:.95em}
blockquote{margin:.55em 0 .9em;font-weight:600;font-size:1.38em;line-height:1.28;letter-spacing:-.02em}
.panel{padding:1.15em;border-radius:15px;background:#d8f2e2}
.panel blockquote{margin-bottom:.15em;font-weight:500;font-size:1.26em}
code{display:block;padding:1.2em;background:#172931;color:#edf5f0;border-radius:14px;line-height:1.95;font-size:.87em;overflow-wrap:anywhere;margin:1em 0}
code b{color:#a7f1cc}code i{color:#9aaeb5;font-style:normal}
small{color:#bed0d4;overflow-wrap:anywhere}article small{color:#465d63}
.stat{display:flex;gap:2em;margin-top:1.25em;font-size:.9em;color:#c0cfd2}
.stat strong{font-size:1.65em;letter-spacing:-.025em;display:block;color:#fff}
.tag{display:inline-block;background:#ffedbf;color:#5f4814;padding:.38em .75em;border-radius:8px;font-weight:650;font-size:.85em}
.rule{border-top:1px solid #cad6d0;margin-top:.9em;padding-top:1em}
.rule strong{display:block;color:#246345;margin-top:.35em}
footer{border-top:1px solid #3d474c;border-bottom:0}#next{background:#a7f1cc;color:#13271f}
#next:hover{background:#ccf9e2}.actions{gap:.4em}
.results{margin-top:1em;font-variant-numeric:tabular-nums}
.meter{height:.85em;margin:.45em 0 1.1em;background:#dae3de;border-radius:6px;overflow:hidden}
.meter span{display:block;height:100%;background:#587389;border-radius:5px}
.meter .tuned{background:#137854}
.track{display:grid;grid-template-columns:27fr 4fr 17fr;gap:3px;margin:1.35em 0 .5em;color:#efffef;text-align:center}
.track b{background:#215949;font-size:.82em;padding:.8em 0}.track b:first-child{border-radius:10px 0 0 10px}
.track b:nth-child(2){background:#e7c66b;color:#292010}.track b:last-child{background:#315969;border-radius:0 10px 10px 0}
@media(max-width:1080px){nav button{padding:.6em .45em}header{flex-wrap:wrap}}
@media(max-width:700px){nav{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:850px),(max-aspect-ratio:6/5){
main{padding:0 5vw}header{flex-wrap:wrap;gap:.65em}nav{width:100%;justify-content:space-between}
nav button{padding:.6em .42em;font-size:.84em}section{grid-template-columns:1fr;gap:1.6em}
h1{font-size:clamp(36px,8.5vw,58px)}main>div{padding:1.8em 0}
article{padding:1.25em;border-radius:18px}article,section,section>div{min-width:0;overflow-wrap:anywhere}
.row{flex-wrap:wrap;gap:.5em}.stat{gap:1.5em}.hint{display:none}footer{gap:.3em}
footer button{padding:.7em;font-size:.85em}blockquote{font-size:1.22em}.panel blockquote{font-size:1.12em}
}
@media print{body{color:#111;background:#fff}header,footer,nav{display:none}section,section[hidden]{display:block;break-after:page}p,small,.meta,h1 em,.stat,.stat strong{color:#222}article{box-shadow:none}}
</style></head><body><main>
<header><div class="brand"><svg viewBox="0 0 36 36" aria-hidden="true"><path d="M5 30V6l26 24V6" stroke="#a7f1cc" fill="none" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/></svg>Nexo <span>Kora</span></div>
<nav aria-label="Pasos"><button>01 · Código</button><button>02 · Borrador</button><button>03 · Revisión</button>$extra_tabs</nav>
</header><div aria-live="polite">
<section><div><div class="meta">Bandeja de creadores · Caso ficticio</div>
<h1>Una consulta, <em>una llamada.</em></h1>
<p>Nexo detectó en el código una llamada a Opus para pedir un borrador. La llamada no se ejecutó.</p>
<div class="stat"><div><strong>$files</strong>archivos analizados</div><div><strong>$scan_ms ms</strong>de escaneo</div></div></div>
<article><div class="meta">Consulta de ejemplo</div><blockquote>“$question”</blockquote>
<div class="row"><small>$path</small><small>Línea $line</small></div>
<code><i>$line</i> &nbsp;answer = <b>client.messages.create(</b><br>
&nbsp;&nbsp;&nbsp;&nbsp;model="$provider_model",<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;…<br>&nbsp;&nbsp;&nbsp;&nbsp;)</code>
<div class="row"><strong>$call</strong><small>Git · $sha</small></div></article></section>
<section hidden><div><div class="meta">Kora · Registro de un caso ficticio</div>
<h1>Un borrador <em>basado en la guía.</em></h1>
<p>El modelo usó la guía de creadores para redactar una respuesta a la consulta.</p>
<small>$model</small>
<div class="stat"><div><strong>$inference s</strong>de inferencia</div><div><strong>$cold s</strong>con carga inicial</div></div></div>
<article><div class="meta">Consulta</div><blockquote>“$question”</blockquote>
<div class="panel"><div class="meta">Borrador local</div><blockquote>$draft</blockquote></div>
<div class="rule"><strong>Guía · $title</strong><p>$source</p></div></article></section>
<section hidden><div><div class="meta">Kora · Dos controles registrados</div>
<h1>La decisión <em>queda en el equipo.</em></h1>
<p>El borrador espera revisión humana. Las otras consultas se resolvieron sin invocar al modelo.</p>
<div class="stat"><div><strong>0</strong>llamadas externas</div><div><strong>0</strong>mensajes enviados</div></div></div>
<article><div class="row"><div class="meta">Bandeja de ejemplo</div><span class="tag">Sin enviar</span></div>
<div class="rule">“$question”<strong>Revisar el borrador</strong></div>
<div class="rule">“$handoff”<strong>Derivar a una persona</strong></div>
<div class="rule">“$quiet”<strong>Sin respuesta</strong></div></article></section>
$extra_pages</div><footer><small id="count">01 / 0$page_count</small><small class="hint">Ejemplo ficticio · Usá ← y → para navegar</small>
<div class="actions"><button id="prev">← Anterior</button><button id="next">Siguiente →</button></div></footer>
</main><script>$script</script></body></html>""")


def render(data, *, three_macs=False):
    scan, e = data["scan"], data["evidence"]
    site, = scan["candidates"]
    fixture = json.dumps([e["question"], e["guide"], e["controls"]], sort_keys=True)
    if (data["synthetic"] is not True or hashlib.sha256(fixture.encode()).hexdigest() != FIXTURE
            or e["delivered"] is not False or e["external_calls"] != 0
            or site["model"] != "claude-opus-4-1-20250805"
            or site["path"] != "kapso/drafts.py" or site["evidence"] != "anthropic.messages.create"
            or not re.fullmatch(r"[a-f0-9]{40}", scan["sha"])
            or e["model"] != "mlx-community/Qwen3-4B-Instruct-2507-4bit"
            or not isinstance(e["draft"], str) or not 0 < len(e["draft"].strip()) <= 1200
            or any(type(v) is not int or v < 0 for v in
                   (scan["files"], site["line"], data["scan_ms"], e["inference_ms"], e["cold_ms"]))):
        raise ValueError("Se necesita el resultado sintético completo de split_demo --infer.")
    controls = {row["action"]: row["question"] for row in e["controls"]}

    def seconds(ms):
        return f"{ms/1000:.3f}".replace(".", ",")

    fields = dict(files=scan["files"], scan_ms=data["scan_ms"], path=site["path"], line=site["line"],
                  sha=scan["sha"][:12], call=site["evidence"], provider_model=site["model"],
                  model=e["model"], question=e["question"],
                  source=e["guide"]["content"], title=e["guide"]["title"], draft=e["draft"],
                  inference=seconds(e["inference_ms"]), cold=seconds(e["cold_ms"]),
                  handoff=controls["handoff"], quiet=controls["no_reply"])
    extras = [("04 · Tres Mac", PHYSICAL), ("05 · Entrega", HANDOFF),
              ("06 · Prueba", _comparison())] if three_macs else []
    return PAGE.substitute(script=JS, page_count=3 + len(extras),
                           extra_tabs="".join(f"<button>{label}</button>" for label, _ in extras),
                           extra_pages="".join(page for _, page in extras),
                           script_hash=base64.b64encode(hashlib.sha256(JS.encode()).digest()).decode(),
                           **{k: html.escape(str(v)) for k, v in fields.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("result", nargs="?", type=Path, help="result.json generado con split_demo --infer")
    source.add_argument("--recorded", action="store_true", help="Usar el registro sintético incorporado")
    parser.add_argument("--three-macs", action="store_true",
                        help="Agregar el ensayo físico independiente de Qwen2.5 14B")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if (args.result and args.result.stat().st_size > 1 << 20) or args.output.suffix.lower() != ".html":
            raise ValueError
        page = render(RECORDED if args.recorded else json.loads(args.result.read_bytes()),
                      three_macs=args.three_macs)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(page)
    except (ValueError, TypeError, KeyError, OSError, RecursionError):
        parser.error("Usá el JSON sintético de split_demo --infer y una ruta HTML nueva.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
