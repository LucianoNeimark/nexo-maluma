#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -B -c 'from nexo.weights import ready; exit(not ready())'; then
    ./nexo.sh setup
fi
if [ "$#" -eq 0 ]; then set -- demo; fi
exec .venv/bin/python -B -m examples.product.lab "$@"
