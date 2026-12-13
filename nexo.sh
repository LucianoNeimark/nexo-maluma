#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
requirements=(requirements.txt requirements-coordinator.txt)
for module in nexo/product nexo/pipeline; do
    if [ -f "$module/requirements.txt" ]; then
        requirements+=("$module/requirements.txt")
    fi
done
if ! cat "${requirements[@]}" | cmp -s - .venv/.installed; then
    if [ "$(uname -sm)" != "Darwin arm64" ]; then
        echo "Nexo requiere una Mac con Apple Silicon y Python 3.12." >&2
        exit 1
    fi
    if ! command -v python3.12 >/dev/null; then
        echo "Instalá Python 3.12. Por ejemplo, brew install python@3.12" >&2
        exit 1
    fi
    python3.12 -m venv .venv
    packages=()
    for file in "${requirements[@]}"; do packages+=(-r "$file"); done
    .venv/bin/python -m pip install --disable-pip-version-check "${packages[@]}"
    cat "${requirements[@]}" > .venv/.installed
fi

command_name="${1:-demo}"
if [ "$#" -gt 0 ]; then shift; fi
if [ "$command_name" = test ]; then exec .venv/bin/python -m pytest -q "$@"; fi
if ! .venv/bin/python -c 'from nexo.weights import ready; exit(not ready())'; then
    .venv/bin/python -m nexo.weights
fi
export HF_HUB_OFFLINE=1
case "$command_name" in
    setup) echo "Nexo listo para usar sin conexión." ;;
    comunidad|empresas) exec .venv/bin/python -B empresas/iniciar.py --open "$@" ;;
    demo) exec .venv/bin/python -m nexo --open "$@" ;;
    server) exec .venv/bin/python -m nexo "$@" ;;
    worker) exec .venv/bin/python -m nexo.worker "$@" ;;
    *) echo "Uso: ./nexo.sh [setup|demo|comunidad|server|worker|test]" >&2; exit 2 ;;
esac
