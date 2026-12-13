"""Run the local panel, optional VPN worker endpoint and voluntary local workers."""
import argparse
import asyncio
import ipaddress
import os
import secrets
import signal
import sys
import threading
import webbrowser
from pathlib import Path
from contextlib import nullcontext

import uvicorn

from .checkpoints import leadership
from .coordinator import create_app, worker_app
from .model import Engine, LocalModel, read_rows
from .weights import ROOT
from .worker import PRIVATE_NETWORKS, connect


class Listener(uvicorn.Server):
    # Both listeners share the event loop and a single shutdown handler.
    def capture_signals(self):
        return nullcontext()


def server(app, host, port):
    return Listener(uvicorn.Config(app, host=host, port=port, access_log=False,
                                   proxy_headers=False, log_level="warning"))


async def serve(args):
    vpn_url = f"http://{args.vpn_ip}:{args.vpn_port}" if args.vpn_ip else None
    local_url = f"http://127.0.0.1:{args.port}"
    token = os.environ.pop("NEXO_TOKEN", "") if vpn_url else ""
    generated = not token
    token = token or secrets.token_urlsafe(32)
    if len(token) < 24 or not all(33 <= ord(char) <= 126 for char in token):
        raise SystemExit("Usá un token aleatorio de al menos 24 caracteres ASCII sin espacios.")

    engine = Engine(read_rows("eval"))
    runs = Path(os.environ.get("NEXO_RUNS", ROOT / "runs"))
    try:
        with leadership(runs, engine) as leader:
            panel = create_app(engine, read_rows("train"), token, runs, vpn_url=vpn_url,
                               leader=leader, lease_seconds=args.lease_seconds,
                               business_port=args.port)
            await listen(args, panel, engine, token, generated, vpn_url, local_url)
    finally:
        engine.pool.shutdown()


async def listen(args, panel, engine, token, generated, vpn_url, local_url):
    listeners = [server(panel, "127.0.0.1", args.port)]
    if vpn_url:
        listeners.append(server(worker_app(panel), args.vpn_ip, args.vpn_port))

    tasks = [asyncio.create_task(listener.serve()) for listener in listeners]
    processes = []
    local_tasks = []
    stopping = threading.Event()
    loop = asyncio.get_running_loop()
    done = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, done.set)

    try:
        while not all(s.started for s in listeners):
            if done.is_set() or any(t.done() for t in tasks):
                return
            await asyncio.sleep(0.05)
        print(f"Panel local en {local_url} · Ctrl+C para cerrar", flush=True)
        if vpn_url:
            print(f"Endpoint de nodos en {vpn_url}", flush=True)
            if generated:
                print(f"Clave efímera para los nodos de confianza: {token}", flush=True)
        for i in range(args.nodes):
            if not args.isolated:
                task = asyncio.create_task(asyncio.to_thread(
                    connect, LocalModel(engine), local_url, token, f"Nodo-{i+1:02}", stopping))
                task.add_done_callback(lambda _: done.set())
                local_tasks.append(task)
                continue
            processes.append(await asyncio.create_subprocess_exec(
                sys.executable, "-m", "nexo.worker", "--name", f"Nodo-{i + 1:02}",
                "--url", local_url, env={**os.environ, "NEXO_TOKEN": token},
                start_new_session=True))
        if args.open:
            webbrowser.open(local_url)
        await done.wait()
    finally:
        stopping.set()
        for listener in listeners:
            listener.should_exit = True
        for process in processes:
            if process.returncode is None:
                process.terminate()
        await asyncio.gather(*(p.wait() for p in processes))
        await asyncio.gather(*tasks)
        await asyncio.gather(*local_tasks)


def main():
    parser = argparse.ArgumentParser(description="Nexo · Entrenamiento distribuido de Qwen")
    parser.add_argument("--nodes", type=int, default=3, choices=range(0, 9),
                        help="Cantidad de nodos de entrenamiento en esta Mac")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--isolated", action="store_true", help="Usar un proceso por nodo local")
    parser.add_argument("--open", action="store_true", help="Abrir el panel en el navegador")
    parser.add_argument("--vpn-ip", help="IP privada asignada a esta Mac por la VPN")
    parser.add_argument("--vpn-port", type=int, default=8766)
    parser.add_argument("--lease-seconds", type=float, default=15,
                        help="Tiempo sin señales antes de reasignar un lote (predeterminado 15 s)")
    args = parser.parse_args()
    if not 0 < args.lease_seconds < 60:
        parser.error("La reserva debe durar entre 0 y 60 segundos, sin incluirlos.")
    if not all(1 <= p <= 65535 for p in [args.port, args.vpn_port]):
        parser.error("Puerto inválido.")
    if args.vpn_ip:
        try:
            addr = ipaddress.IPv4Address(args.vpn_ip)
        except ValueError:
            parser.error("Ingresá una dirección IPv4.")
        if not any(addr in net for net in PRIVATE_NETWORKS):
            parser.error("Usá la dirección privada de tu VPN.")
    elif not args.nodes:
        parser.error("Indicá --vpn-ip si no hay nodos locales.")
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
