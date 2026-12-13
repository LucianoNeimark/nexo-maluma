#!/bin/bash
# Build a self-contained public download from an explicit file list.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN NEXO_JOIN_CODE NEXO_SWARM_RUNS
export COPYFILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Se necesita Apple Silicon.";exit 1; }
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
export HF_HUB_OFFLINE=1
mkdir -p .build dist
stage=$(mktemp -d "$PWD/.build/mac-release.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
kit="$stage/Nexo-Mac"
app="$kit/Nexo.app"
resources="$app/Contents/Resources"
lib="$resources/lib"
model="$lib/.cache/$(basename "$weights")"
mkdir -p "$model" "$lib"/{runtime,data,licenses,nexo/pipeline,nexo/product,examples/product,scripts}     "$app/Contents/MacOS" "$stage/Nexo.iconset"
cp nexo/{__init__,weights,worker,model}.py "$lib/nexo/"
cp nexo/pipeline/{__init__,checkpoint,encoding,engine,manifest,model,profile,runtime,session,tasks,transport}.py "$lib/nexo/pipeline/"
cp nexo/product/{__init__,cloud_node,mac_join,wan,wan_bundle,wan_calibrate,wan_fit,wan_lab,wan_pipeline,wan_probe}.py "$lib/nexo/product/"
cp nexo/product/swarm_{dynamic,hub,monitor,pieces,plan,share,state,train}.py "$lib/nexo/product/"
cp examples/product/{lab,swarm}.py "$lib/examples/product/"
cp scripts/split_worker.py "$lib/scripts/"
touch "$lib"/{scripts,examples,examples/product}/__init__.py
cp data/{train,eval}.jsonl "$lib/data/"
cp licenses/Qwen-{LICENSE,NOTICE}.txt "$lib/licenses/"
cp -c "$weights"/{model.safetensors,config.json,tokenizer_config.json,tokenizer.json} "$model/"
cp -cR "$runtime"/{bin,lib,licenses,share} "$lib/runtime/"
chmod 755 "$lib/runtime"
cp macos/Contribute.plist "$app/Contents/Info.plist"
xcrun swift macos/Icon.swift "$stage/Nexo.iconset"
iconutil --convert icns "$stage/Nexo.iconset" --output "$resources/Nexo.icns"
xcrun swiftc -swift-version 6 -O -target arm64-apple-macosx14.0 -parse-as-library macos/{PowerSession,Contribute}.swift -o "$app/Contents/MacOS/Nexo"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict --architecture arm64 "$app"

cat > "$kit/Aportar.command" <<'GUEST'
#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/Nexo.app/Contents/Resources/lib"
export NEXO_SWARM_RUNS="$HOME/Library/Application Support/Nexo/runs/swarm"
exec ./runtime/bin/python3.12 -I -B -u -c '
import os, sys
sys.path.insert(0, os.getcwd())
from nexo.product.mac_join import main
main()
'
GUEST
cat > "$kit/Coordinar.command" <<'HOST'
#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/Nexo.app/Contents/Resources/lib"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN NEXO_JOIN_CODE
export NEXO_SWARM_RUNS="$HOME/Library/Application Support/Nexo/runs/swarm"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
if [[ "${1-}" == "--keep-awake" ]]; then
    shift
    echo "La coordinadora seguirá despierta durante esta sesión, incluso en batería. Mantenela enchufada."
    # exec keeps this PID. The assertion follows the host, not the terminal window.
    /usr/bin/caffeinate -i -w "$$" </dev/null &
fi
exec ./runtime/bin/python3.12 -I -B -u -c '
import os, runpy, sys
sys.path.insert(0,os.getcwd())
runpy.run_module("examples.product.swarm",run_name="__main__",alter_sys=True)
' host "$@"
HOST
for launcher in "$kit"/*.command; do chmod 755 "$launcher"; /bin/bash -n "$launcher"; done
cat > "$kit/LEEME.txt" <<'README'
Nexo para Mac · Apple Silicon · macOS 14 o posterior
https://nexo-rondas.vercel.app/unirse/

Para aportar, abrí Nexo.app, pegá el código privado y elegí Aportar.
Dejá la app abierta. Podés desconectarte cuando quieras. Si activás
«Mantener despierta solo con corriente», la pantalla puede apagarse. Nexo
pausa el aporte con batería o calor excesivo. Reintenta tras un minuto
estable si la Mac está despierta y la invitación sigue vigente.
Como alternativa de Terminal, abrí Aportar.command, ingresá el código y
escribí APORTAR para confirmar. Mantené la carpeta completa.

Los códigos nxw_ son para trabajo por rondas. La Mac ejecuta Qwen con
ejemplos sintéticos y envía ajustes y métricas al coordinador de Nexo por HTTPS.
No se requiere VPN. El equipo comparte un modelo y un conjunto de ejemplos.

Los códigos nexo1. son para reparto por capas. Conectá Tailscale y aceptá
la invitación a la Mac coordinadora. Se intercambian mediciones, tensores,
réplicas y piezas del ajuste dentro del equipo. Los dos formatos de ajuste
corresponden a entrenamientos distintos.

Para coordinar, seguí https://nexo-rondas.vercel.app/coordinar/
Coordinar.command inicia el modo por capas. Los resultados de esa sesión
se guardan en ~/Library/Application Support/Nexo/runs/swarm.
Para impedir el reposo automático de la coordinadora, usá
./Coordinar.command --keep-awake desde Terminal en esta carpeta. Es opcional
y dura hasta que finaliza el proceso. Mantenela enchufada, porque a diferencia
de los participantes la coordinadora sigue trabajando incluso en batería.

Sumate solo a equipos de confianza. Nunca publiques tu código de invitación.
Esta compilación tiene firma local y no está notarizada por Apple. Si macOS
bloquea la apertura, consultá con quien coordina. Respetá las políticas de tu Mac.
README

(cd "$lib" && ./runtime/bin/python3.12 -I -B - <<'PY'
import os, sys
sys.path.insert(0, os.getcwd())
from nexo.product import cloud_node, mac_join
from examples.product import swarm
from scripts.split_worker import serve
from nexo.pipeline.manifest import verify_config
from nexo.weights import ready
verify_config()
if not ready():
    raise SystemExit("Falló la verificación del modelo.")
for split in ("train", "eval"):
    cloud_node._rows(split)
PY
)
"$py" -B scripts/check_mac_release.py "$kit"
if [[ "${1-}" == "--stage-only" ]]; then
    [[ $# -eq 2 && ! -e "$2" ]] || exit 2
    mv "$kit" "$2"
    exit 0
fi
ditto --norsrc --noextattr -c -k --keepParent "$kit" "$stage/Nexo-Mac.zip"
(cd "$stage" && shasum -a 256 Nexo-Mac.zip > Nexo-Mac.zip.sha256)
mkdir -p dist/Nexo-Mac
mv "$stage"/{Nexo-Mac.zip,Nexo-Mac.zip.sha256} dist/Nexo-Mac/
cat dist/Nexo-Mac/Nexo-Mac.zip.sha256
