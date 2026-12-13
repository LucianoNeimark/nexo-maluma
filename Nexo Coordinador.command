#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export NEXO_RUNS="${NEXO_RUNS:-runs/vpn}" HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
unset NEXO_TOKEN

if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:8775/api/state 2>/dev/null | grep -q '"mode":"vpn"'; then
    echo "Ya hay un coordinador activo. La clave está en su terminal original."
    open http://127.0.0.1:8775
    exit 0
fi

# Suggest a Tailscale address only on a local tunnel. The user confirms the
# address explicitly before we listen on it. Other private VPNs can be typed.
suggestion=$(/sbin/ifconfig | awk '
    /^[^[:space:]]/ { tunnel = ($1 ~ /^utun[0-9]+:/) }
    tunnel && $1 == "inet" {
        split($2, octet, ".")
        if (octet[1] == 100 && octet[2] >= 64 && octet[2] < 128) {
            address = $2
            n++
        }
    }
    END { if (n == 1) print address }')
echo "Nexo · Coordinador para la VPN"
echo "Conectá esta Mac a la misma VPN que los nodos. La IP debe pertenecer a esta Mac."
if [[ -n "$suggestion" ]]; then
    read -r -p "IPv4 de la VPN (Enter para usar $suggestion) " address
    address=${address:-$suggestion}
else
    read -r -p "IPv4 de la VPN de esta Mac " address
fi
if [[ -z "$address" ]] || ! /sbin/ifconfig | awk -v chosen="$address" '
    $1 == "inet" && $2 == chosen {found = 1}
    END {exit !found}'; then
    echo "Esa IP no aparece en esta Mac. Comprobá tu VPN y volvé a abrir el coordinador."
    exit 1
fi
echo "El panel se abrirá en esta Mac. Compartí solo la IP y la clave de sesión con el equipo."
echo "Mantené esta terminal abierta. Ctrl+C cierra el coordinador."
args=(--nodes 1 --port 8775 --vpn-ip "$address" --vpn-port 8766 --open)
if [[ -x .venv/bin/python || -n "${NEXO_REPLICA_DIR:-}" || -d nexo/pipeline || -d nexo/product ]]; then
    exec ./nexo.sh server "${args[@]}"
fi
if [[ -x .build/runtime/bin/python3.12 ]] && .build/runtime/bin/python3.12 -B -c 'from nexo.weights import ready; raise SystemExit(not ready())'; then
    export HF_HUB_OFFLINE=1
    exec .build/runtime/bin/python3.12 -B -m nexo "${args[@]}"
fi
exec ./nexo.sh server "${args[@]}"
