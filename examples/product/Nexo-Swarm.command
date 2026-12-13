#!/bin/bash
# Run a swarm from a checkout. The portable ZIP has one launcher per role.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN NEXO_RUNS
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
if [[ $# -eq 0 ]]; then set -- demo; fi
case "$1" in
    demo|host|join|-h|--help) ;;
    *) echo "Uso: ./examples/product/Nexo-Swarm.command [demo|host|join] [opciones]" >&2; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python -B -c 'from nexo.weights import ready; raise SystemExit(not ready())'; then
    ./nexo.sh setup
fi
export HF_HUB_OFFLINE=1
exec .venv/bin/python -B -u -m examples.product.swarm "$@"
