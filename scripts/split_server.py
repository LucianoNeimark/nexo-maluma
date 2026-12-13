"""Standalone integration harness. No v1 engine, UI or full model on the driver."""
import argparse
import asyncio
import getpass
import ipaddress
import os
import signal
from contextlib import nullcontext
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware

from nexo.pipeline.api import install
from nexo.worker import PRIVATE_NETWORKS


class Listener(uvicorn.Server):
    def capture_signals(self):
        return nullcontext()


def apps(runs, token):
    options = dict(docs_url=None, redoc_url=None, openapi_url=None)
    admin, vpn = FastAPI(**options), FastAPI(**options)
    admin.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    admin.state.training_lock = asyncio.Lock()
    vpn.mount("/pipeline", install(admin, runs=runs, token=token))
    return admin, vpn


async def serve(args):
    token = os.environ.pop("NEXO_TOKEN", "")
    if args.vpn_ip:
        token = token or getpass.getpass("Clave efímera compartida: ")
        if not 24 <= len(token) <= 256 or not all(33 <= ord(c) < 127 for c in token):
            raise ValueError("Usá una clave efímera ASCII de 24 a 256 caracteres sin espacios.")
    admin, vpn = apps(Path(os.getenv("NEXO_RUNS", "runs/ensayo-split")), token)
    endpoints = [(admin, "127.0.0.1", args.port)]
    if args.vpn_ip:
        endpoints.append((vpn, args.vpn_ip, args.vpn_port))
    listeners = [Listener(uvicorn.Config(app, host=ip, port=port, access_log=False,
                          log_level="warning", proxy_headers=False)) for app, ip, port in endpoints]
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    jobs = [asyncio.create_task(listener.serve()) for listener in listeners]
    try:
        while not all(listener.started for listener in listeners):
            if any(job.done() for job in jobs) or stop.is_set():
                return
            await asyncio.sleep(.05)
        print(f"Panel API en http://127.0.0.1:{args.port}/api/pipeline/state", flush=True)
        await stop.wait()
    finally:
        # Finish the training barrier and release our remote stages before the VPN listener.
        for listener, job in zip(listeners, jobs):
            listener.should_exit = True
            await job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8875)
    parser.add_argument("--vpn-ip", type=ipaddress.IPv4Address)
    parser.add_argument("--vpn-port", type=int, default=8766)
    args = parser.parse_args()
    if args.vpn_ip:
        if not any(args.vpn_ip in n for n in PRIVATE_NETWORKS):
            parser.error("Se requiere una IPv4 privada.")
        args.vpn_ip = str(args.vpn_ip)
    if not all(1 <= port <= 65535 for port in (args.port, args.vpn_port)):
        parser.error("Puerto inválido.")
    asyncio.run(serve(args))
