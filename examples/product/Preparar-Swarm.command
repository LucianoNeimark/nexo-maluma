#!/bin/bash
# A single private Apple Silicon kit. Each role is chosen after extraction.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN NEXO_RUNS
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
if [[ "$(uname -sm)" != "Darwin arm64" || "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]]; then
    echo "Usá una Mac Apple Silicon con macOS 14 o posterior." >&2
    exit 1
fi
if [[ ! -f examples/product/swarm.py ]]; then
    echo "Falta examples/product/swarm.py. Revisá la versión del repositorio." >&2
    exit 1
fi

runtime="$PWD/.build/runtime"
py="$runtime/bin/python3.12"
[[ -x "$py" ]] || ./scripts/build_runtime.sh
if ! "$py" -B -c 'from nexo.weights import ready; raise SystemExit(not ready())'; then
    "$py" -B -m nexo.weights
fi
weights=$("$py" -B -c 'from nexo.pipeline.manifest import verify_config
from nexo.weights import WEIGHTS
verify_config()
print(WEIGHTS)')

# Keep user runs, network status, private settings and model cache metadata out.
stage=$(mktemp -d "$PWD/.build/swarm.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
export COPYFILE_DISABLE=1 HF_HUB_OFFLINE=1
kit="$stage/Nexo-Swarm"
lib="$kit/lib"
model="$lib/.cache/$(basename "$weights")"
mkdir -p "$model" "$lib"/{runtime,data,licenses,nexo/pipeline,nexo/product,examples/product,scripts}
cp nexo/{__init__,weights,worker}.py "$lib/nexo/"
cp nexo/pipeline/{__init__,checkpoint,encoding,engine,manifest,model,profile,runtime,session,tasks,transport}.py "$lib/nexo/pipeline/"
cp nexo/product/{__init__,wan,wan_bundle,wan_calibrate,wan_fit,wan_lab,wan_pipeline,wan_probe}.py "$lib/nexo/product/"
cp nexo/product/swarm_{dynamic,hub,monitor,pieces,plan,share,state,train}.py "$lib/nexo/product/"
cp examples/product/{lab,swarm}.py "$lib/examples/product/"
cp scripts/split_worker.py "$lib/scripts/"
touch "$lib"/{scripts,examples,examples/product}/__init__.py
cp data/{train,eval}.jsonl "$lib/data/"
cp licenses/Qwen-{LICENSE,NOTICE}.txt "$lib/licenses/"
cp -c "$weights"/{model.safetensors,config.json,tokenizer_config.json,tokenizer.json} "$model/"
cp -cR "$runtime"/{bin,lib,licenses,share} "$lib/runtime/"

write_launcher() {
    local file="$kit/$1.command" role="$2"
    sed "s/@ROLE@/$role/g" > "$file" <<'LAUNCHER'
#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/lib"
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN NEXO_RUNS
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
exec ./runtime/bin/python3.12 -I -B -u -c '
import os, runpy, sys
sys.path.insert(0, os.getcwd())
runpy.run_module("examples.product.swarm", run_name="__main__", alter_sys=True)
' @ROLE@ "$@"
LAUNCHER
    chmod 700 "$file"
    /bin/bash -n "$file"
}
write_launcher Coordinar host
write_launcher Aportar join

cat > "$kit/LEEME.txt" <<'README'
Nexo Swarm · Prueba privada
Necesitás una Mac Apple Silicon con macOS 14 o posterior. Descomprimí todo.
El kit incluye Python, MLX, Qwen 0,5B y ejemplos sintéticos.

Varias Macs · Usen Tailscale con acceso entre participantes de confianza.
Una persona abre Coordinar.command y comparte la invitación por privado.
Las demás abren Aportar.command y siguen las indicaciones en Terminal.
Para ver el progreso, abrí https://nexo-rondas.vercel.app/sesion/ en la
Mac que coordina. El navegador lee las métricas desde esa misma Mac.

Nexo mide el tiempo de cómputo y la red. Reparte las 24 capas entre 2 y 9
Macs y puede dejar equipos de reserva. Si cambia el grupo, retoma desde
el último paso confirmado cuando hay capacidad suficiente. Al finalizar,
las Macs comparten entre sí partes verificadas del adaptador entrenado.
Dejá la Mac despierta hasta que termine. Control+C para salir.
No publiques el ZIP, la invitación ni las claves. Si macOS bloquea el
paquete sin notarizar, consultá con quien lo preparó.
Licencias en lib/licenses y lib/runtime.
README

# Check the staged copy with the portable interpreter and only its own sources.
(cd "$lib" && ./runtime/bin/python3.12 -I -B - <<'PY'
import os
import sys
sys.path.insert(0, os.getcwd())
from examples.product import swarm
from scripts.split_worker import serve
from nexo.pipeline.manifest import verify_config
from nexo.weights import ready

verify_config()
if not ready():
    raise SystemExit("El modelo del kit no pasó la verificación.")
PY
)
ditto --norsrc --noextattr -c -k --keepParent "$kit" "$stage/Nexo-Swarm.zip"
(cd "$stage" && shasum -a 256 Nexo-Swarm.zip > Nexo-Swarm.zip.sha256)
out="$PWD/dist/Nexo-Swarm"
mkdir -p "$out"
mv "$stage"/{Nexo-Swarm.zip,Nexo-Swarm.zip.sha256} "$out/"
echo "Kit privado en $out"
echo "Compartí Nexo-Swarm.zip y su SHA-256 solo con tu equipo. La invitación se genera al coordinar."
