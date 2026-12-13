"""Standalone panel on the v1 coordinator. Never exposes a VPN listener."""
import argparse
import asyncio
import os
import secrets
import signal
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import Field

from nexo.__main__ import server
from nexo.coordinator import Start, create_app
from nexo.model import Engine, LocalModel, read_rows
from nexo.product.api import install
from nexo.product.datasets import load_split
from nexo.product.guard import guard_panel
from nexo.weights import ROOT
from nexo.worker import connect

# The v1 coordinator assigns exactly one Job per node per round.
V1_ROWS_PER_NODE = 160


class TaskStart(Start):
    task_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


def make_panel(engine, token, runs):
    examples = read_rows("train")
    app = create_app(engine, examples, token, runs)
    # Newer coordinators may register the module directly.
    if any(r.path == "/api/product" for r in app.routes):
        return app

    # On v1, reuse the real coordinator's HTTP contracts and mutable dataset.
    # Only this launcher adapts /state and /start. The production mount is independent.
    endpoints = {r.path: r.endpoint for r in app.routes if r.path in {"/api/state", "/api/start"}}
    router = APIRouter()
    task_id = None

    @router.get("/api/state")
    async def state():
        return dict(await endpoints["/api/state"](), task_id=task_id,
                    capabilities={"product": True, "resume": False, "pipeline": False})

    @router.post("/api/start")
    async def start(settings: TaskStart):
        nonlocal task_id
        current = await state()
        if current["status"] in ("training", "evaluating"):
            raise HTTPException(409, "Ya hay una corrida activa.")
        try:
            def data(split):
                if settings.task_id is None:
                    return read_rows(split)
                return load_split(runs, settings.task_id, split)
            train, validation = data("train"), data("eval")
        except (ValueError, OSError):
            raise HTTPException(422, "La tarea no existe o sus datos cambiaron.") from None
        # Recheck presence after validating the files. A node may have timed out.
        workers = (await state())["workers"]
        online = sum(node["status"] != "offline" for node in workers)
        if not online:
            raise HTTPException(409, "Esperá a que se conecte al menos un nodo.")
        capacity = V1_ROWS_PER_NODE * online
        if len(train) > capacity:
            raise HTTPException(
                422,
                f"Train tiene {len(train)} ejemplos. Con {online} nodos conectados, "
                f"v1 admite hasta {capacity} ({V1_ROWS_PER_NODE} por nodo). "
                "Reducí el conjunto de entrenamiento o sumá nodos.",
            )
        previous = examples[:], engine.rows
        examples[:], engine.rows = train, validation
        try:
            await endpoints["/api/start"](Start(rounds=settings.rounds))
        except Exception:
            examples[:], engine.rows = previous
            raise
        task_id = settings.task_id
        return await state()

    app.router.routes[:] = [r for r in app.routes if r.path not in endpoints]
    app.router.routes[0:0] = router.routes
    guard_panel(app, admin_only=True)
    install(app, runs=runs)
    return app


async def serve(port, nodes):
    engine = Engine(read_rows("eval"))
    token = secrets.token_urlsafe(32)
    runs = Path(os.getenv("NEXO_RUNS", ROOT / "runs" / "product"))
    app = make_panel(engine, token, runs)
    listener = server(app, "127.0.0.1", port)
    url = f"http://127.0.0.1:{port}"
    stopping = threading.Event()
    workers = []
    task = asyncio.create_task(listener.serve())
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, setattr, listener, "should_exit", True)
    try:
        while not listener.started:
            if task.done():
                await task
                return
            await asyncio.sleep(.05)
        print(f"Nexo · {url}/#producto · {nodes} nodos lógicos en una Mac", flush=True)
        workers = [asyncio.create_task(asyncio.to_thread(
            connect, LocalModel(engine), url, token, f"Local-{i+1}", stopping))
            for i in range(nodes)]
        await asyncio.wait([task, *workers], return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopping.set()
        listener.should_exit = True
        await asyncio.gather(task, *workers)
        engine.pool.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8876)
    parser.add_argument("--nodes", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("El puerto debe estar entre 1024 y 65535.")
    asyncio.run(serve(args.port, args.nodes))
