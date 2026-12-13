"""Planificar Qwen 14B con tres Macs. No descarga pesos ni inicia entrenamiento."""
import argparse
import asyncio
import getpass
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time

import httpx
import uvicorn
from fastapi import FastAPI

from examples.product import swarm
from examples.product.lab import log, tailnet_host
from nexo.pipeline.transport import MIME
from nexo.product.swarm_budget import budget
from nexo.product.swarm_capacity import build_table
from nexo.weights import ROOT
from scripts.split_worker import serve

PORT = 8791
PREFIX = "nexo14."


def invitation(address, port, token):
    return PREFIX + swarm.invitation(address, port, token).removeprefix("nexo1.")


def decode(code):
    if not isinstance(code, str) or not code.startswith(PREFIX):
        raise ValueError("Usá una invitación de planificación nexo14.")
    return swarm.decode("nexo1." + code[len(PREFIX):])


def _auth(token):
    # Replacing a visible invitation prefix cannot turn it into a training key.
    return hmac.digest(token.encode("ascii"), b"nexo/placement-14/v1", "sha256").hex()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    roles = parser.add_subparsers(dest="command", required=True)
    for role in ("host", "join"):
        cmd = roles.add_parser(role, allow_abbrev=False)
        cmd.add_argument("--root", type=Path, default=ROOT / ".cache" / "qwen14-bf16",
                         help="Directorio local con config.json y model.safetensors.index.json")
        cmd.add_argument("--ram-mib", type=int, help="Tope voluntario de RAM utilizable")
        cmd.add_argument("--disk-mib", type=int, help="Tope voluntario de disco libre")
        if role == "host":
            cmd.add_argument("--port", type=int, default=PORT)
            cmd.add_argument("--wait", type=int, default=90, help="Espera en segundos")
    args = parser.parse_args(argv)
    if any(n is not None and n < 0 for n in (args.ram_mib, args.disk_mib)):
        parser.error("Los límites en MiB no pueden ser negativos.")
    if args.command == "host" and not (1024 <= args.port <= 65535 and 1 <= args.wait <= 3600):
        parser.error("Puerto o espera fuera de rango.")
    return args


def prepare(args):
    """Verify local files before inviting peers. A later offer rechecks the budget."""
    from nexo.product.swarm_agree import Offer

    root = args.root.expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Indicá con --root el directorio local de metadatos de Qwen 14B.")
    table = build_table(root / "config.json", root / "model.safetensors.index.json")

    def read():
        return budget(root, ram_mib=args.ram_mib, disk_mib=args.disk_mib)

    log("Verificando los archivos locales de Qwen 14B…")
    current = read()
    log(f"Oferta local · RAM {current['ram_mib']} MiB · disco {current['disk_mib']} MiB · "
        f"fragmentos verificados {current['cached']}")
    return Offer(table, read)


def _write(filename, data):
    folder = ROOT / "runs" / "placement" / (time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4))
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = folder / filename
    raw = json.dumps(dict(data, preflight_only=True), ensure_ascii=False, allow_nan=False, indent=2)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf8") as f:
        f.write(raw + "\n")
    log(f"Resultado local · {path}")
    return path


def _describe(name, stage):
    log(f"{name} · etapa {stage['stage']} · capas {stage['start']}–{stage['end']-1} · "
        f"RAM mínima {stage['ram_mib']} MiB · disco adicional {stage['disk_mib']} MiB · "
        f"fragmentos faltantes {stage['download']}")


async def host(args, offer, address):
    from nexo.product.swarm_agree import BudgetHub, agree

    token = secrets.token_hex(24)
    hub = BudgetHub(_auth(token))
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/pipeline", hub.app)
    with socket.socket() as sock:
        sock.bind((address, args.port))
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error",
                                proxy_headers=False, timeout_graceful_shutdown=4))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(12):
                while not server.started:
                    if serving.done():
                        raise RuntimeError("No se pudo iniciar la sesión privada.")
                    await asyncio.sleep(.05)
            log("Compartí este código por privado con al menos dos Macs de confianza.")
            log(invitation(address, args.port, token))
            plan = await agree(hub, offer, wait=args.wait, progress=log)
        finally:
            try:
                await hub.finish()
            finally:
                server.should_exit = True
                await serving
    log(f"Plan confirmado · cortes {plan['cuts']}")
    for name in plan["stages"]:
        _describe(name, plan["nodes"][name])
    log("Solo planificación. Verificá los cortes y la memoria en el motor antes de descargar.")
    if plan["cuts"] == [0, 27, 31, 48]:
        log("Cortes de la versión 7f9719c. El cálculo supone etapas residentes en disco y memoria.")
    elif plan["matches_reference_cuts"]:
        log("Cortes de la versión 0a9692c.")
    else:
        log("Este reparto requiere un motor generativo que admita cortes configurables.")
    _write("plan.json", plan)


def join(offer):
    code = getpass.getpass("Invitación nexo14 (oculta) · ").strip()
    address, port, token = decode(code)
    tailnet_host(address)
    name = "N-" + secrets.token_hex(4)
    headers = {"Authorization": "Bearer " + _auth(token), "Content-Type": MIME,
               "Accept-Encoding": "identity"}
    with httpx.Client(base_url=f"http://{address}:{port}", headers=headers, timeout=25,
                      trust_env=False, follow_redirects=False) as client:
        try:
            serve(client, name, offer)
        except (OSError, httpx.HTTPError):
            if not offer.finished:
                raise RuntimeError("Se interrumpió la sesión. Revisá Tailscale y la invitación.") from None
    if not offer.finished:
        raise RuntimeError("Faltó la confirmación final.")
    if offer.accepted is None:
        log("La sesión terminó sin asignarte una etapa.")
        return
    _describe(name, offer.accepted)
    _write("assignment.json", dict(node=name, assignment=offer.accepted))


def main(argv=None):
    args = arguments(argv)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RuntimeError("Usá una Terminal interactiva para la sesión privada.")
    os.environ.pop("NEXO_TOKEN", None)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    log("Solo planificación de Qwen 14B. No se descargan pesos ni se entrena.")
    log("El motor generativo de referencia admite cortes 0/18/34/48 y ajusta las últimas cuatro capas.")
    log("La sesión comparte presupuestos de RAM, disco y números de fragmentos verificados.")
    tailnet_host()
    offer = prepare(args)
    if args.command == "host":
        asyncio.run(host(args, offer, tailnet_host()))
    else:
        join(offer)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Planificación interrumpida.")
    except TimeoutError:
        sys.exit("No se confirmó un reparto a tiempo. Revisá la conexión y los presupuestos.")
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, EOFError) as exc:
        sys.exit(f"Nexo 14B · {exc}")
