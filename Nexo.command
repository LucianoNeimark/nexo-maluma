#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:8765/api/state 2>/dev/null | grep -q '"available_run"'; then
    open http://127.0.0.1:8765/
else
    exec ./nexo.sh demo
fi
