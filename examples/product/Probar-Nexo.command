#!/bin/bash
# Double-click this file on a prepared Mac. Only Python reads the operator key.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_JOIN_CODE NEXO_VERIFY_TEAM NEXO_COORDINATOR_KEY NEXO_TOKEN NEXO_NODE_TOKEN
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1

dialog() {
    osascript - "$1" "$2" "$3" <<'APPLESCRIPT'
on run args
    set heading to item 1 of args
    set explanation to item 2 of args
    set actionName to item 3 of args
    set choices to {"Cerrar"}
    if actionName is not "" then set end of choices to actionName
    try
        return button returned of (display dialog explanation with title heading buttons choices default button 1 cancel button 1)
    on error number -128
        return "Cerrar"
    end try
end run
APPLESCRIPT
}

fail() {
    echo "$1" >&2
    dialog "Nexo · Prueba sin completar" "$1" "" >/dev/null || true
    exit 1
}

[[ $# -eq 0 ]] || fail "Abrí Probar-Nexo.command con doble clic, sin argumentos."
if [[ "$(uname -sm)" != "Darwin arm64" || "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]]; then
    fail "Necesitás una Mac con Apple Silicon y macOS 14 o posterior."
fi
echo "Nexo · Verificando la instalación local…"
if [[ ! -x .venv/bin/python || ! -f tests/product/cloud_disconnect.py || ! -f nexo/product/cloud_node.py ]] ||
   ! .venv/bin/python -B -c '
import importlib.util, sys
from nexo.weights import ready
from nexo.pipeline.manifest import verify_config
if sys.version_info[:2] != (3, 12) or not ready() or not all(
    importlib.util.find_spec(m) for m in ("mlx", "mlx_lm", "httpx", "safetensors", "numpy")
):
    sys.exit(1)
verify_config()
' 2>/dev/null; then
    fail "Prepará esta copia del proyecto con ./nexo.sh setup y volvé a abrir Probar-Nexo.command."
fi

operator_file="$HOME/Library/Application Support/Nexo/equipo/nexo-equipo.txt"
if [[ ! -f "$operator_file" || ! -r "$operator_file" ]]; then
    operator_file=$(osascript 2>/dev/null <<'APPLESCRIPT'
try
    return POSIX path of (choose file with prompt "Elegí tu archivo privado de operador de Nexo (.txt)" of type {"txt"})
on error number -128
    return ""
end try
APPLESCRIPT
    ) || fail "No se pudo abrir el selector de archivos de macOS."
    [[ -n "$operator_file" ]] || exit 0
    [[ -f "$operator_file" && -r "$operator_file" ]] || fail "No se pudo leer el archivo seleccionado."
fi

plan="Esta Mac entrenará cuatro rondas con dos procesos y ejemplos sintéticos. Nexo coordinará por Internet en un equipo privado de prueba. Se enviarán ajustes y métricas.

En la ronda 2 se cortará un proceso para comprobar si el otro recupera el trabajo. Después, Nexo repetirá el entrenamiento sin cortes y comparará los resultados.

Dejá la Mac despierta y Terminal abierta hasta ver «Prueba verificada»."
choice=$(dialog "Nexo · Probar la recuperación" "$plan" "Probar Nexo") || fail "No se pudo confirmar la prueba."
[[ "$choice" == "Probar Nexo" ]] || exit 0

# Keep progress visible and recognize only the relative result directory.
exec 3>&1
if ! folder=$(
    .venv/bin/python -B -u tests/product/cloud_disconnect.py --run-private-test --operator-file "$operator_file" |
    while IFS= read -r line; do
        printf '%s\n' "$line" >&3
        if [[ "$line" =~ runs/remote/[0-9a-f]{32} ]]; then
            printf '%s' "${BASH_REMATCH[0]}"
        fi
    done
); then
    fail "No se pudo verificar la recuperación. Revisá el último mensaje de Terminal antes de volver a intentar."
fi
exec 3>&-
if [[ ! "$folder" =~ ^runs/remote/[0-9a-f]{32}$ || ! -f "$folder/report.json" ]]; then
    fail "No se encontró el informe de esta prueba. Revisá los mensajes de Terminal."
fi
echo "Prueba verificada · $folder/report.json"
result="El otro proceso recuperó el lote de la ronda 2. Las evaluaciones y el mejor ajuste coinciden con la repetición sin cortes.

Guardamos el informe y el ajuste en $folder."
choice=$(dialog "Nexo · Prueba verificada" "$result" "Ver resultados") || exit 0
if [[ "$choice" == "Ver resultados" ]]; then
    open "$folder"
fi
