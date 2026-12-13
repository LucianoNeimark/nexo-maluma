"""Ajuste de Qwen 14B en tres Mac con un límite de una hora de cómputo."""
import argparse
import asyncio
import hashlib
import ipaddress
import json
import os
import re
import stat
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from tokenizers import Tokenizer

from nexo.pipeline.large import QWEN14
from nexo.pipeline.transport import Hub, machine_id
from nexo.weights import ROOT
from . import shard14, train14

CUTS = (0, 27, 31, 48)
NODES = ("draft14-0", "draft14-1")
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
VPN = ipaddress.ip_network("100.64.0.0/10")
SYSTEM = "Respondé en español con una indicación breve para la aplicación ficticia Nube."
EXAMPLES = (
    ("¿Cómo creo una lista?", "Abrí Listas, elegí Nueva lista y escribí un nombre."),
    ("¿Dónde cambio el idioma?", "Abrí Preferencias y elegí Idioma."),
    ("¿Dónde veo las tareas terminadas?", "Entrá en Tareas y elegí el filtro Completadas."),
    ("¿Cómo cambio el color de una lista?", "Abrí la lista y elegí Color en el menú de opciones."),
    ("¿Cómo marco una tarea como importante?", "Abrí la tarea y tocá la estrella junto al título."),
    ("¿Dónde encuentro mis notas?", "Abrí Notas desde el menú principal."),
    ("¿Cómo activo el modo oscuro?", "Entrá en Preferencias y elegí Oscuro en Apariencia."),
    ("¿Cómo ordeno las tareas?", "Abrí Tareas y elegí un criterio en Ordenar."),
    ("¿Cómo agrego una tarea?", "Abrí Tareas y elegí Nueva tarea."),
    ("¿Dónde cambio el tamaño del texto?", "Abrí Preferencias y elegí Tamaño del texto."),
)


def examples():
    """ChatML with completion-only targets, including the final EOS."""
    path = shard14.WEIGHTS / "tokenizer.json"
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file() or path.stat().st_size > 16 << 20:
        raise ValueError("Falta el tokenizador local de Qwen 14B.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Tokenizador de Qwen 14B incorrecto.")
    tokenizer = Tokenizer.from_buffer(raw)
    eos = tokenizer.token_to_id("<|im_end|>")
    rows = []
    for question, answer in EXAMPLES:
        prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                  f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
        tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
        labels = tokenizer.encode(answer, add_special_tokens=False).ids + [eos]
        inputs = tokens + labels[:-1]
        if eos != 151645 or len(inputs) + 1 > min(110, shard14.MAX_TOKENS):
            raise ValueError("Ejemplo de soporte inválido.")
        rows.append((inputs, labels))
    return rows


class DraftHub(Hub):
    """Only accept the two named forward workers on the authenticated channel."""
    async def _route(self, meta, arrays):
        if meta.get("name") not in NODES:
            raise HTTPException(403, "Nodo desconocido.")
        return await super()._route(meta, arrays)


def application(hub):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.mount("/drafts14/pipeline", hub.app)
    return app


class Status:
    """Private, atomically replaced progress. No raw tensors, credentials or peer IDs."""
    def __init__(self, output, steps):
        self.output = output
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.data = dict(run=uuid.uuid4().hex, model=QWEN14["model"], revision=shard14.REVISION,
                         cuts=list(CUTS), steps=steps, step=0, train=8, valid=2,
                         tokenizer_sha256=TOKENIZER_SHA256, mode="physical_macs", clients={})

    def update(self, **changes):
        with self.lock:
            self.data.update(changes, elapsed_ms=round((time.monotonic() - self.started) * 1000))
            if "wait_ms" in self.data:
                self.data["active_ms"] = max(0, self.data["elapsed_ms"] - self.data["wait_ms"])
            with tempfile.NamedTemporaryFile(mode="w", dir=self.output, delete_on_close=False) as tmp:
                json.dump(self.data, tmp, allow_nan=False, indent=2)
                tmp.close()
                os.replace(tmp.name, self.output / "status.json")


def placement(hub):
    peers = hub.nodes()
    machines = tuple(peers.get(name, {}).get("machine") for name in NODES)
    ids = (*machines, machine_id())
    if (all(isinstance(v, str) and v != "0" * 32 and re.fullmatch("[0-9a-f]{32}", v)
            for v in ids) and len(set(ids)) == 3):
        return machines
    return None


async def wait_ready(hub, signal, status):
    previous = None
    while True:
        peers = hub.nodes()
        machines = placement(hub)
        try:
            info = signal.lstat()
        except FileNotFoundError:
            info = None
        if info and (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                     or info.st_nlink != 1 or signal.resolve() != signal.absolute()):
            raise ValueError("La señal local debe ser un archivo regular propio.")
        connected = [name for name in NODES if name in peers]
        current = (connected, bool(machines), bool(info))
        if previous != current:
            status.update(status="waiting", connected=connected, physical_ready=bool(machines),
                          start_requested=bool(info))
            previous = current
        if machines and info:
            return machines
        await asyncio.sleep(.5)


def checked_output(index, length, info, tensors):
    fields = ("pid", "peak_bytes", "budget_bytes", "physical_bytes", "recommended_bytes")
    if (not isinstance(info, dict) or info.get("revision") != shard14.REVISION
            or type(info.get("stage")) is not int or info["stage"] != index
            or info.get("cuts") != list(CUTS) or any(type(v) is not int for v in info["cuts"])
            or any(type(info.get(k)) is not int or info[k] <= 0 for k in fields)
            or not info["peak_bytes"] <= info["budget_bytes"] <= min(info["physical_bytes"], info["recommended_bytes"])
            or not isinstance(tensors, dict) or tensors.keys() != {"x"}):
        raise ValueError("Respuesta de etapa incompatible.")
    y = tensors["x"]
    if (not isinstance(y, np.ndarray) or y.dtype != np.float32
            or y.shape != (1, length, shard14.WIDTH) or not np.isfinite(y).all()):
        raise ValueError("Activaciones remotas inválidas.")
    return y


async def prefixes(hub, rows, machines, status):
    attempt = uuid.uuid4().hex
    start_bytes = hub.transfer_bytes
    worker = {}
    summary = {}
    hashes = [hashlib.sha256(), hashlib.sha256()]

    async def forward(index, step, x):
        node = NODES[index]
        if not machines or placement(hub) != machines:
            raise ConnectionError("Cambió la ubicación de los nodos.")
        meta = dict(run=status.data["run"], attempt=attempt, stage=index, step=step,
                    op="draft_forward", revision=shard14.REVISION)
        started = time.monotonic()
        info, arrays = await hub.call(node, meta, {"x": x}, timeout=240)
        if placement(hub) != machines:
            raise ConnectionError("Cambió la ubicación de los nodos.")
        y = checked_output(index, x.shape[1], info, arrays)
        limits = {key: info[key] for key in ("budget_bytes", "physical_bytes", "recommended_bytes")}
        signature = (info["pid"], limits)
        if worker.setdefault(node, signature) != signature:
            raise ConnectionError("El proceso remoto o su presupuesto cambió.")
        report = summary.setdefault(node, dict(stage=index, rows=0, peak_bytes=0, elapsed_ms=0,
                                               sent_bytes=0, received_bytes=0, **limits))
        hashes[index].update(y.tobytes())
        report["activation_sha256"] = hashes[index].hexdigest()
        report["elapsed_ms"] += round((time.monotonic() - started) * 1000)
        report["rows"] += 1
        report["sent_bytes"] += x.nbytes
        report["received_bytes"] += y.nbytes
        report["peak_bytes"] = max(report["peak_bytes"], info["peak_bytes"])
        status.update(clients=summary, transfer_bytes=hub.transfer_bytes - start_bytes)
        return y

    queue = asyncio.Queue(maxsize=1)
    results = []

    async def first():
        for i, (tokens, _) in enumerate(rows):
            await queue.put(await forward(0, i, np.asarray([tokens], np.int32)))

    async def second():
        for i, (_, labels) in enumerate(rows):
            results.append((await forward(1, i, await queue.get()), labels))

    async with asyncio.TaskGroup() as group:
        group.create_task(first())
        group.create_task(second())
    return results


async def run(hub, signal, status, budget_bytes):
    stop = threading.Event()

    def report(step):
        if stop.is_set() or time.monotonic() >= deadline:
            raise TimeoutError
        status.update(step=step)

    try:
        # Waiting for the private signal and both clients never uses a GPU.
        async with asyncio.timeout(max(0, status.started + 7200 - time.monotonic())):
            machines = await wait_ready(hub, signal, status)
        deadline = time.monotonic() + 3600
        async with asyncio.timeout(3600):
            status.update(status="preparing", wait_ms=round((time.monotonic() - status.started) * 1000))
            rows = await asyncio.to_thread(examples)
            memory = await asyncio.to_thread(train14.limits, budget_bytes, block_layers=4)
            corpus_sha = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
            status.update(status="prefix", local=memory, corpus_sha256=corpus_sha)
            features = await prefixes(hub, rows, machines, status)
            status.update(status="training")
            target = status.output / "adapter"
            tune = train14.tune
            if getattr(status, "adaptive", False):
                from .runtime14 import tune
            metrics = await asyncio.to_thread(tune, features[:8], features[8:], status.data["steps"],
                                              target, budget_bytes, report=report, block_layers=4)
            manifest = train14.verify_checkpoint(target, metrics["manifest_sha256"])
            if (manifest["steps"] != status.data["steps"] or
                    any(manifest[k] != metrics[k] for k in ("config_sha256", "adapter_sha256", "steps"))):
                raise ValueError("El manifiesto del ajuste no coincide.")
            status.update(status="completed", metrics=metrics)
            return machines
    except BaseException as error:
        stop.set()
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        status.update(status="failed", error=type(error).__name__)
        raise


async def post_training(hub, machines, status, args):
    """Keep advisory measurements separate from the verified training receipt."""
    budget = args.budget_mib << 20
    if getattr(args, "evaluate", False):
        from .evaluate14 import evaluate

        def report(record):
            with tempfile.NamedTemporaryFile(mode="w", dir=status.output, delete_on_close=False) as tmp:
                json.dump(record, tmp, ensure_ascii=False, allow_nan=False, indent=2)
                tmp.close()
                os.replace(tmp.name, status.output / "evaluation.json")

        async with asyncio.timeout(1800):
            await evaluate(hub, machines, status, budget, n=16, report=report)
    # A cancelled decode can release a worker. Commit all paired scores first.
    if getattr(args, "demo", False) or getattr(args, "short_demo", False):
        from .sample14 import generate
        await generate(hub, machines, status, budget, short=getattr(args, "short_demo", False))


async def serve(args, token):
    hub = DraftHub(token)
    status = Status(args.output, args.steps)
    status.adaptive = getattr(args, "adaptive", False)
    status.update(status="starting")
    server = uvicorn.Server(uvicorn.Config(application(hub), host=args.bind, port=args.port,
                           proxy_headers=False, access_log=False, log_level="error",
                           server_header=False, ws="none", lifespan="off", limit_concurrency=12))
    async def listen():
        try:
            await server.serve()
        except SystemExit as error:
            # Uvicorn exits on a bind error. Record it before leaving the loop.
            raise ConnectionError("No se pudo abrir la dirección VPN.") from error

    serving = asyncio.create_task(listen())
    job = None
    try:
        while not server.started:
            if serving.done():
                await serving
                raise ConnectionError("No se pudo abrir la dirección VPN.")
            await asyncio.sleep(.05)
        job = asyncio.create_task(run(hub, args.start_file, status, args.budget_mib << 20))
        finished, _ = await asyncio.wait((job, serving), return_when=asyncio.FIRST_COMPLETED)
        if job in finished:
            machines = await job
            await post_training(hub, machines, status, args)
        else:
            raise ConnectionError("El servidor se detuvo.")
    finally:
        server.should_exit = True
        if job and not job.done():
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
        if status.data["status"] not in {"failed", "completed"}:
            status.update(status="failed", error="ConnectionError")
        await serving


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bind", required=True, type=ipaddress.IPv4Address)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start-file", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=24)
    demo = parser.add_mutually_exclusive_group()
    demo.add_argument("--demo", action="store_true",
                      help="Generar un borrador ficticio después de verificar el ajuste.")
    demo.add_argument("--short-demo", action="store_true",
                      help="Generar una respuesta breve sobre pagos en una aplicación ficticia.")
    parser.add_argument("--evaluate", action="store_true",
                        help="Comparar la base y LoRA en 16 consultas sintéticas nuevas sin guía.")
    parser.add_argument("--adaptive", action="store_true",
                        help="Revisar la memoria local después de recibir ambas etapas remotas.")
    parser.add_argument("--budget-mib", type=int, required=True)
    args = parser.parse_args(argv)
    token = os.environ.pop("NEXO_TOKEN", "")
    if not re.fullmatch(r"[!-~]{24,}", token):
        parser.error("Falta NEXO_TOKEN de al menos 24 caracteres ASCII sin espacios.")
    if args.bind not in VPN or not 1 <= args.port <= 65535:
        parser.error("Elegí una IP de la VPN y un puerto válido.")
    if not 1 <= args.steps <= 64 or args.budget_mib <= 0 or tuple(shard14.CUTS) != CUTS:
        parser.error("Revisá los pasos, presupuesto y cortes de Qwen 14B.")
    args.bind = str(args.bind)
    for path in (args.output, args.start_file):
        if path.absolute() != path.resolve() or ROOT / "runs" not in path.absolute().parents or path.exists():
            parser.error("Usá rutas nuevas dentro de runs/ sin enlaces simbólicos.")
    if args.output.absolute() == args.start_file.absolute():
        parser.error("Separá el archivo de inicio del directorio de salida.")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    asyncio.run(serve(args, token))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Coordinador detenido.")
    except Exception as exc:
        raise SystemExit(f"Se detuvo la ejecución ({type(exc).__name__}). Revisá status.json y los informes de evaluación.") from None
