#!/bin/bash
set -eu
cd "$(dirname "$0")"
python="../Nexo Nodo.app/Contents/Resources/runtime/bin/python3.12"
if [[ -f ../nexo/model.py ]]; then
    (cd .. && ./nexo.sh setup)
    python="../.venv/bin/python"
fi
exec "$python" -B iniciar.py --open "$@"
