#!/bin/bash
# Private two-Mac kit. The guest gets only Nexo-A.zip and its checksum.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
if [[ "$(uname -sm)" != "Darwin arm64" || "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]]; then
    echo "Usá una Mac Apple Silicon con macOS 14 o posterior." >&2
    exit 1
fi

runtime="$PWD/.build/runtime"
py="$runtime/bin/python3.12"
[[ -x "$py" ]] || ./scripts/build_runtime.sh
host=$("$py" -B -c 'import ipaddress
from examples.product.lab import tailnet_host
print(ipaddress.IPv4Address(tailnet_host()))')
if ! "$py" -B -c 'from nexo.weights import ready; raise SystemExit(not ready())'; then
    "$py" -B -m nexo.weights
fi
weights=$("$py" -B -c 'from nexo.pipeline.manifest import verify_config
from nexo.weights import WEIGHTS
verify_config()
print(WEIGHTS)')

# Stage only application code, the synthetic corpus, pinned assets and portable runtime.
stage=$(mktemp -d "$PWD/.build/kit.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
export COPYFILE_DISABLE=1
guest="$stage/Nexo-A"
lib="$guest/lib"
model="$lib/.cache/$(basename "$weights")"
mkdir -p "$model" "$lib"/{runtime,data,licenses,nexo/pipeline,nexo/product,examples/product,scripts}
cp nexo/{__init__,weights,worker}.py "$lib/nexo/"
cp nexo/pipeline/{__init__,checkpoint,encoding,engine,manifest,model,profile,runtime,session,tasks,transport}.py "$lib/nexo/pipeline/"
cp nexo/product/{__init__,wan,wan_bundle,wan_calibrate,wan_fit,wan_lab,wan_pipeline,wan_probe}.py "$lib/nexo/product/"
cp data/{train,eval}.jsonl "$lib/data/"
cp licenses/Qwen-{LICENSE,NOTICE}.txt "$lib/licenses/"
cp examples/product/lab.py "$lib/examples/product/"
cp scripts/split_worker.py "$lib/scripts/"
touch "$lib"/{scripts,examples,examples/product}/__init__.py
cp "$weights"/{model.safetensors,config.json,tokenizer_config.json,tokenizer.json} "$model/"
cp -R "$runtime"/{bin,lib,licenses,share} "$lib/runtime/"

sed "s/@HOST@/$host/g" > "$guest/Conectar.command" <<'GUEST'
#!/bin/bash
set -eu
cd "$(dirname "$0")/lib"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
echo "Nexo A · Asignación automática de capas. Pegá la clave temporal cuando se pida. No se verá al escribir."
exec ./runtime/bin/python3.12 -I -B -u -c 'import os,sys,runpy; sys.path.insert(0,os.getcwd()); runpy.run_module("examples.product.lab",run_name="__main__")' join A @HOST@ --port 8778
GUEST
cat > "$guest/LEEME.txt" <<'README'
Nexo A · Prueba privada entre dos Macs de confianza
Mac Apple Silicon, macOS 14 o posterior. El ZIP incluye Python, MLX y Qwen 0,5B.
Conectá Tailscale y verificá que tengas acceso a la Mac B. Descomprimí todo.
Cuando B esté lista, abrí Conectar.command y pegá la clave privada en Terminal.
Si macOS bloquea el paquete sin notarización, avisale a quien lo preparó.
Dejá la Mac despierta durante las dos corridas de dos pasos. Control+C para salir.
B mide la conexión y decide qué capas procesa cada Mac antes de entrenar.
A conserva una réplica local en lib/runs. B recibe tensores,
estado del entrenamiento, mediciones de memoria y velocidad y un identificador
temporal del equipo. Se usan ejemplos sintéticos. No publiques el ZIP ni la clave.
Licencias en lib/licenses y lib/runtime.
README
sed "s/@HOST@/$host/g" > "$stage/Coordinar-B.command" <<'HOST'
#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
exec .build/runtime/bin/python3.12 -B -u -c '
import asyncio, secrets, sys, time
from examples.product.lab import arguments, calibration, host_session, tailnet_host
from nexo.weights import ROOT, ready
ip = tailnet_host()
if ip != "@HOST@" or not ready():
    sys.exit("Cambió la IP o el modelo. Volvé a preparar el paquete.")
args = arguments(["host", "--workers", "A", "--port", "8778", "--wait", "900", "--benchmark"])
if sys.argv[1:] == ["--check"]:
    sys.exit(0)
if not sys.stdout.isatty():
    sys.exit("Abrí Coordinar-B.command en Terminal.")
local = calibration("B", args.max_layers)
folder = ROOT / "runs" / "wan-lab" / (time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4))
folder.mkdir(mode=0o700, parents=True, exist_ok=False)
token = secrets.token_urlsafe(24)
print("Clave temporal para A. Compartila solo por privado. Tenés 15 minutos para conectar.")
print(token)
print("Cuando veas On A, avisale que abra Conectar.command.")
try:
    report = asyncio.run(host_session(args, folder, local, ip, token))
    if not report["training"]["benchmark"]["parity"]["exact"]:
        sys.exit("Las corridas difieren. Revisá el informe.")
except KeyboardInterrupt:
    sys.exit("Prueba detenida.")
' "$@"
HOST
chmod 700 "$guest/Conectar.command" "$stage/Coordinar-B.command"
(cd "$lib" && ./runtime/bin/python3.12 -B -c 'from examples.product.lab import worker
from scripts.split_worker import serve
from nexo.weights import ready
raise SystemExit(not ready())')
ditto --norsrc --noextattr -c -k --keepParent "$guest" "$stage/Nexo-A.zip"
(cd "$stage" && shasum -a 256 Nexo-A.zip > Nexo-A.zip.sha256)
mkdir -p dist
out="$PWD/dist/Nexo-dos-Macs"
if [[ -e "$out" || -L "$out" ]]; then
    out=$(mktemp -d "$out.XXXXXXXX")
else
    mkdir "$out"
fi
mv "$stage"/{Coordinar-B.command,Nexo-A.zip,Nexo-A.zip.sha256} "$out/"
echo "Kit privado en $out"
echo "Compartí Nexo-A.zip y su SHA-256 solo con A. Abrí Coordinar-B.command en esta carpeta."
