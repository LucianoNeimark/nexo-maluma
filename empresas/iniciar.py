"""Abrir el piloto sin exponer el panel ni los archivos de resultados a la red."""
import argparse
import fcntl
import asyncio
from contextlib import nullcontext
import ipaddress
import os
from pathlib import Path
import signal
import webbrowser

import uvicorn

from motor import ROOT, prepare
from plataforma import Platform, apps
from red import NAMES


class Listener(uvicorn.Server):
    def capture_signals(self):
        return nullcontext()


async def serve(a):
    host = a.vpn_ip or "127.0.0.1"
    endpoint = f"http://{host}:{a.worker_port}"
    local = f"http://127.0.0.1:{a.port}"
    p = Platform(a.repo.absolute(), a.output, a.port, endpoint, a.vpn_mode, a.isolated,
                 require_local_data=a.require_local_data)
    # Only one panel may write training reports to this directory at a time.
    lock = (p.home / ".sesion").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Ese proyecto ya está abierto. Usá el panel existente.")
    admin, workers = apps(p)
    servers = [Listener(uvicorn.Config(app, host=ip, port=port, access_log=False, proxy_headers=False,
                                       log_level="warning", ws="none", timeout_graceful_shutdown=10))
               for app,ip,port in ((admin, "127.0.0.1", a.port), (workers, host, a.worker_port))]
    if not a.vpn_mode and not a.isolated:
        servers = servers[:1]
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    tasks = [asyncio.create_task(s.serve()) for s in servers]
    try:
        while not all(s.started for s in servers):
            if any(t.done() for t in tasks) or stop.is_set():
                return
            await asyncio.sleep(.1)
        print(f"Nexo · {local} · Ctrl+C para cerrar", flush=True)
        if a.vpn_mode:
            print(f"Nodos de confianza · {endpoint} · {a.vpn_mode}")
            for i, key in enumerate(p.tokens, 1):
                print(f"Clave efímera del puesto {i} · {key}", flush=True)
        if a.open:
            webbrowser.open(local)
        await stop.wait()
    finally:
        p.cancel()
        for listener in servers:
            listener.should_exit = True
        await asyncio.gather(*tasks)
        lock.close()


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=ROOT/"tienda")
    cli.add_argument("--output", type=Path, default=ROOT/"runs")
    cli.add_argument("--port", type=int, default=8790)
    cli.add_argument("--worker-port", type=int, default=8791)
    cli.add_argument("--vpn-ip")
    cli.add_argument("--vpn-mode", choices=NAMES)
    cli.add_argument("--require-local-data", action="store_true",
                     help="Exigir un lote propio en todos los puestos de la red federada.")
    cli.add_argument("--open", action="store_true")
    cli.add_argument("--isolated", action="store_true", help="Un proceso MLX por nodo en local.")
    args = cli.parse_args()
    if not (1 <= args.port <= 65535 and 1 <= args.worker_port <= 65535 and args.port != args.worker_port):
        cli.error("Elegí dos puertos válidos y distintos.")
    if bool(args.vpn_ip) != bool(args.vpn_mode):
        cli.error("Usá --vpn-ip y --vpn-mode juntos.")
    if args.require_local_data and args.vpn_mode != "federated":
        cli.error("--require-local-data solo se usa con --vpn-mode federated.")
    prepare()
    if args.vpn_ip:
        from nexo.worker import PRIVATE_NETWORKS
        ip = ipaddress.IPv4Address(args.vpn_ip)
        if not any(ip in net for net in PRIVATE_NETWORKS):
            cli.error("Se requiere la IPv4 privada del túnel.")
    asyncio.run(serve(args))


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
