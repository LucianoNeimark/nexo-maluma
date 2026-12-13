"""Nexo Swarm · Entrenamiento compartido con participantes de confianza."""
import argparse
import asyncio
import base64
from contextlib import nullcontext
import getpass
import hashlib
import hmac
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import time

import httpx
import uvicorn
from fastapi import FastAPI

from examples.product.lab import TAILNET, calibration, log, tailnet_host
from nexo.pipeline import tasks
from nexo.pipeline.profile import MAX_STAGES
from nexo.pipeline.transport import MIME
from nexo.product.swarm_hub import SwarmHub
from nexo.product.swarm_pieces import PieceStore, seeder
from nexo.product.swarm_share import PeerShare, distribute
from nexo.product.swarm_state import state_digest
from nexo.product.swarm_train import _publish, train
from nexo.product.wan_fit import _run
from nexo.product.wan_lab import Participant
from nexo.weights import ROOT, ready


def invitation(address, port, token):
    """One private capability per session. Never pass it on the command line."""
    ip = IPv4Address(address)
    if ip not in TAILNET or not 1024 <= port <= 65535 or not re.fullmatch("[a-f0-9]{48}", token):
        raise ValueError("Datos de sesión inválidos.")
    data = ip.packed + port.to_bytes(2, "big") + bytes.fromhex(token)
    return "nexo1." + base64.urlsafe_b64encode(data).decode("ascii")


def decode(code):
    if not re.fullmatch(r"nexo1\.[A-Za-z0-9_-]{40}", code):
        raise ValueError("Código de Nexo inválido.")
    data = base64.urlsafe_b64decode(code[6:])
    result = str(IPv4Address(data[:4])), int.from_bytes(data[4:6], "big"), data[6:].hex()
    if invitation(*result) != code:
        raise ValueError("Código de Nexo inválido.")
    return result


class Volunteer(Participant):
    def __init__(self, info, folder, share):
        super().__init__(dict(info, stage_limit=MAX_STAGES), folder / "replica")
        self.share = share

    def execute(self, meta, arrays):
        op = meta["op"]
        if op.startswith("share_"):
            if self.finished or self.stage.model is not None:
                raise ValueError("Intercambio fuera de turno.")
            return self.share.execute(meta, arrays)
        result = super().execute(meta, arrays)
        if op == "init":
            start, end = meta["cuts"][meta["stage"]:meta["stage"] + 2]
            log(f"Procesando la capa {end}" if start + 1 == end
                else f"Procesando las capas {start+1}–{end}")
        return result


def contribute(own, address, port, token, info, folder, seed=True):
    from scripts.split_worker import serve

    store = PieceStore()
    key = hmac.digest(token.encode(), b"nexo-swarm/pieces-v1", "sha256").hex()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": MIME, "Accept-Encoding": "identity"}
    with seeder(store, own, key) if seed else nullcontext(0) as listen:
        share = PeerShare(store, listen, key, folder)
        handler = Volunteer(info, folder, share)
        with httpx.Client(base_url=f"http://{address}:{port}", headers=headers, timeout=25,
                          trust_env=False, follow_redirects=False) as client:
            try:
                serve(client, info["name"], handler)
            except (OSError, httpx.HTTPError):
                if not handler.finished:
                    raise RuntimeError("Se cortó la conexión. Revisá la sesión y Tailscale.") from None
    log(f"{info['name']} · sesión finalizada")
    if share.done:
        log(f"Adaptador verificado · {folder / 'adapter.safetensors'}")
    else:
        log("No se recibió el adaptador completo.")


def _local():
    """The test subprocess can only connect to the local machine."""
    port, token, info, folder = json.load(sys.stdin)
    contribute("127.0.0.1", "127.0.0.1", port, token, info, Path(folder))


class Rehearsal:
    def __init__(self, port, token, local, folder):
        self.port, self.token, self.local, self.folder = port, token, local, folder
        self.children = {}
        self.stopped = None

    async def add(self):
        name = "N-" + secrets.token_hex(4)
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-c", "from examples.product.swarm import _local; _local()",
            cwd=ROOT, stdin=asyncio.subprocess.PIPE)
        self.children[name] = proc
        info = dict(self.local, name=name, coordinator=False)
        proc.stdin.write(json.dumps([self.port, self.token, info, str(self.folder / name)]).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        return name

    async def stop_after_forward(self, name):
        proc = self.children[name]
        proc.kill()
        self.stopped = name
        log(f"Prueba de caída · {name} · salida {await proc.wait()} durante el segundo paso")

    async def close(self):
        for proc in self.children.values():
            try:
                await asyncio.wait_for(proc.wait(), timeout=4)
            except TimeoutError:
                proc.kill()
                await proc.wait()

    async def verify(self, report):
        ref, saved = await _run(["B"], [0, 24], None, self.folder / "reference",
                                tasks.load(self.folder, None), report["steps"], None)
        distribution = report["distribution"]
        copies = sorted(set(self.children) - {self.stopped})
        plans = [len(e["stages"]) for e in report["events"] if e["event"] == "plan"]
        report["demo_checks"] = dict(
            recovery=bool(self.stopped and plans[:3] == [len(copies)+1, len(copies), len(copies)+1] and
                          report["contributions"].get(self.stopped) == 1 and
                          any(e["event"] == "recovery" and e["step"] == 1 for e in report["events"])),
            state_exact=state_digest(saved) == report["state_sha256"],
            losses_exact=ref["losses"] == report["losses"],
            peer_exchange=distribution["peer_pieces"] > 0,
            replicas_exact=distribution["complete"] == copies and all(
                hashlib.sha256((self.folder / name / "adapter.safetensors").read_bytes()).hexdigest()
                == report["adapter_sha256"] for name in copies))
        _publish(self.folder, report)
        log(f"Verificación de la demo · {report['demo_checks']}")
        if not all(report["demo_checks"].values()):
            raise RuntimeError("La prueba no coincide con la referencia. Revisá report.json.")


async def session(args, local, folder, address, view=None):
    demo = args.command == "demo"
    token = secrets.token_hex(24)
    with socket.socket() as sock:
        sock.bind((address, 0 if demo else args.port))
        port = sock.getsockname()[1]
        test = Rehearsal(port, token, local, folder) if demo else None
        hub = SwarmHub(token, demo=demo, after_forward=test.stop_after_forward if test else None)
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        app.mount("/pipeline", hub.app)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error",
                                 proxy_headers=False, timeout_graceful_shutdown=4))
        serving = asyncio.create_task(server.serve(sockets=[sock]))

        latest = None

        def observe(report, *, stopped=False):
            nonlocal latest
            latest = report
            if view and view.enabled:
                # Publish completion only after the verified adapter exchange.
                if (not stopped and report and report["events"][-1]["event"] == "complete"
                        and "distribution" not in report):
                    return
                view.update(report, hub.available(), target=args.steps, stopped=stopped)

        async def replacement(step):
            if step == 2:
                name = await test.add()
                async with asyncio.timeout(35):
                    while name not in hub.available():
                        if test.children[name].returncode is not None:
                            raise RuntimeError("No pudo entrar el reemplazo.")
                        await asyncio.sleep(.1)
                log(f"Relevo listo · {name}")

        try:
            async with asyncio.timeout(12):
                while not server.started:
                    if serving.done():
                        raise RuntimeError("No se pudo iniciar el coordinador.")
                    await asyncio.sleep(.05)
            observe(None)
            if test:
                log("Demo local · un solo equipo · procesos y entrenamiento reales")
                for _ in range(args.min_peers):
                    await test.add()
            else:
                if view and view.enabled:
                    log("Seguí la sesión en esta Mac · https://nexo-rondas.vercel.app/sesion/")
                else:
                    log("Monitor local no disponible. El entrenamiento sigue en Terminal.")
                log("Compartí este código solo con participantes de confianza, por privado.")
                log(invitation(address, port, token))
                log("Dejá esta ventana abierta. El código vence cuando se cierra la sesión.")
            report = await train(hub, local, folder, steps=args.steps, quantum=args.quantum,
                                 wait=args.wait, min_peers=args.min_peers, demo=demo, progress=log,
                                 on_commit=replacement if test else None, observe=observe,
                                 policy=args.policy, min_stages=args.min_stages,
                                 max_stages=args.max_stages, rehearse_all=demo)
            hub.freeze()
            report["distribution"] = await distribute(
                hub, (folder / "adapter.safetensors").read_bytes(), progress=log)
            _publish(folder, report)
            observe(report)
        except BaseException:
            observe(latest, stopped=True)
            raise
        finally:
            hub.freeze()
            try:
                await hub.finish()
            finally:
                server.should_exit = True
                try:
                    await serving
                finally:
                    if test:
                        await test.close()
        if test:
            await test.verify(report)
        log(f"Aportes por nodo en pasos confirmados · {report['contributions']}")
        log(f"SHA-256 · {report['adapter_sha256']}")
        log(f"Informe · {folder / 'report.json'}")
        if view and view.enabled:
            # Leave the final, read-only snapshot available for a polling browser.
            await asyncio.sleep(4)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("host", "join", "demo"):
        cmd = commands.add_parser(mode)
        if mode == "demo":
            cmd.add_argument("--workers", dest="min_peers", type=int, default=2, choices=range(2, 9))
            cmd.set_defaults(max_layers=24, steps=4, quantum=2, wait=60, policy="dynamic",
                             min_stages=2, max_stages=MAX_STAGES)
            continue
        cmd.add_argument("--max-layers", type=int, default=24, choices=range(1, 25), metavar="1..24")
        if mode == "join":
            cmd.add_argument("--no-seed", action="store_true", help="No servir piezas a otros nodos")
            continue
        cmd.add_argument("--policy", choices=("dynamic", "rotate"), default="dynamic",
                         help="Optimizar el tiempo estimado o rotar grupos de hasta tres Macs")
        cmd.add_argument("--min-stages", type=int, default=2, choices=range(2, MAX_STAGES+1))
        cmd.add_argument("--max-stages", type=int, default=MAX_STAGES, choices=range(2, MAX_STAGES+1))
        cmd.add_argument("--port", type=int, default=8790)
        cmd.add_argument("--steps", type=int, default=20, choices=range(1, 21), metavar="1..20")
        cmd.add_argument("--quantum", type=int, default=2, choices=range(1, 21), metavar="1..20")
        cmd.add_argument("--min-peers", type=int, default=1, choices=range(1, 9))
        cmd.add_argument("--wait", type=int, default=900)
    args = parser.parse_args(argv)
    if args.command == "host" and (args.min_stages > args.max_stages or (
            args.policy == "rotate" and (args.min_stages != 2 or args.max_stages != MAX_STAGES))):
        parser.error("Los límites de etapas requieren el modo dinámico y un intervalo válido.")
    if args.command == "host" and not (1024 <= args.port <= 65535 and 1 <= args.wait <= 3600):
        parser.error("Puerto o tiempo de espera inválido.")
    return args


def session_folder():
    base = Path(os.environ.get("NEXO_SWARM_RUNS") or ROOT / "runs" / "swarm")
    folder = base / (time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4))
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return folder


def main():
    args = arguments()
    os.environ.pop("NEXO_TOKEN", None)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
    if not ready():
        raise RuntimeError("Prepará el proyecto con ./nexo.sh setup.")
    if args.command != "demo" and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RuntimeError("Usá una Terminal interactiva para las invitaciones privadas.")
    own = "127.0.0.1" if args.command == "demo" else tailnet_host()
    if args.command == "join":
        log("El equipo compartirá cómputo, tensores y el adaptador final con la sesión privada.")
        address, port, token = decode(getpass.getpass("Código de Nexo (oculto) · ").strip())
        tailnet_host(address)
    folder = session_folder()
    log(f"Carpeta de sesión · {folder}")
    if args.command == "join":
        info = dict(calibration("A", args.max_layers), name="N-" + secrets.token_hex(4))
        contribute(tailnet_host(), tailnet_host(address), port, token, info, folder, not args.no_seed)
    else:
        from nexo.product.swarm_monitor import monitor
        local = calibration("B", args.max_layers)
        with monitor() if args.command == "host" else nullcontext(None) as view:
            asyncio.run(session(args, local, folder, own, view))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Sesión interrumpida.")
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, ExceptionGroup) as exc:
        while isinstance(exc, ExceptionGroup):
            exc = exc.exceptions[0]
        sys.exit(f"Nexo · {exc}")
