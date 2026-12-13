#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV NEXO_TOKEN NEXO_NODE_TOKEN
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
if [[ $# -ne 0 ]]; then
    echo "Abrí Aportar-en-Nexo.command sin argumentos. Pegá la invitación cuando se solicite." >&2
    exit 1
fi
if [[ "$(uname -sm)" != "Darwin arm64" || "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]]; then
    echo "Necesitás una Mac con Apple Silicon y macOS 14 o posterior." >&2
    exit 1
fi
if [[ ! -x .venv/bin/python || ! -f nexo/product/cloud_node.py ]] ||
   ! .venv/bin/python -B -c 'import sys,importlib.util as u; from nexo.weights import ready; sys.exit(not (sys.version_info[:2] == (3,12) and all(u.find_spec(m) for m in ("mlx","mlx_lm","httpx","safetensors","numpy")) and ready()))'; then
    echo "Prepará Nexo en la carpeta del proyecto con ./nexo.sh setup y volvé a abrir este archivo." >&2
    exit 1
fi
exec .venv/bin/python -B -u -m nexo.product.cloud_node
