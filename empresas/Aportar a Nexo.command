#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset NEXO_TOKEN NEXO_NODE_TOKEN
python="../Nexo Nodo.app/Contents/Resources/runtime/bin/python3.12"
if [[ -f ../nexo/model.py ]]; then
    python="../.venv/bin/python"
    if [[ ! -x "$python" || ! -f ../.venv/.installed || ! -d ../.cache ]]; then
        (cd .. && ./nexo.sh setup)
    fi
fi
if [[ ! -x "$python" ]]; then
    echo "Abrí el lanzador desde el repositorio de Nexo o dejá su carpeta junto a Nexo Nodo.app." >&2
    exit 1
fi
exec "$python" -B aportar.py
