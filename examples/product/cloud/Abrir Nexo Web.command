#!/bin/bash
# Local coordinator and browser connector for the hosted Nexo UI.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export NEXO_RUNS="$PWD/runs/online" HF_HUB_DISABLE_TELEMETRY=1
unset NEXO_TOKEN NEXO_REGISTRY NEXO_REPLICA_DIR NEXO_REPLICA_KEY NEXO_STANDBY NEXO_DRAFT_REPO
panel_pid=""
bridge_pid=""
shutdown_nexo_web() {
  if [[ -n "$bridge_pid" ]]; then kill -TERM "$bridge_pid" 2>/dev/null || true; fi
  if [[ -n "$panel_pid" ]]; then kill -TERM "$panel_pid" 2>/dev/null || true; fi
  wait || true
}
trap shutdown_nexo_web EXIT
trap 'exit 0' HUP TERM INT
panel_ready() {
  curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:18965/api/state 2>/dev/null |
    grep -q '"capabilities"'
}
connector_ready() {
  curl --noproxy '*' -fsS --max-time 2 -X OPTIONS -H 'Origin: https://nexo-rondas.vercel.app' \
    http://127.0.0.1:18967/pair -D - -o /dev/null 2>/dev/null |
    grep -iq '^access-control-allow-origin: https://nexo-rondas.vercel.app'
}
if ! panel_ready || ! connector_ready; then
  if ! [[ -x .venv/bin/python ]] || ! .venv/bin/python -c 'import cryptography; from nexo.weights import ready; assert ready()' 2>/dev/null; then
    ./nexo.sh setup
  fi
  export HF_HUB_OFFLINE=1
  if ! panel_ready; then
    .venv/bin/python -B -m nexo --nodes 3 --port 18965 &
    panel_pid=$!
  fi
  if ! connector_ready; then
    .venv/bin/python -B -m nexo.product.bridge --panel 18965 &
    bridge_pid=$!
  fi
fi
for attempt in {1..90}; do
  if panel_ready && connector_ready; then
    echo "Nexo está listo. Elegí Usar solo esta Mac y permití el acceso a la red local."
    open 'https://nexo-rondas.vercel.app/'
    if [[ -n "$panel_pid$bridge_pid" ]]; then
      echo "Dejá esta ventana abierta. Para cerrar Nexo, presioná Ctrl+C."
      wait
    fi
    exit 0
  fi
  sleep 1
done
echo "Nexo no pudo iniciarse. Revisá los mensajes de esta ventana."
exit 1
