"""One event loop owns the roster, training run and both HTTP listeners."""
import asyncio
import base64
import importlib
import binascii
import json
import logging
import random
import re
import secrets
import time
from collections import defaultdict
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .weights import REVISION, ROOT

MAX_NODES = 8
IDLE_TTL = 5
ID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Poll(Payload):
    id: ID
    name: str = Field(min_length=1, max_length=36)
    chip: str = Field(min_length=1, max_length=60)
    revision: str = Field(max_length=64)


class Result(Payload):
    id: ID
    run: ID
    round: int = Field(ge=1, le=12)
    loss: float = Field(ge=0)
    seconds: float = Field(ge=0)
    adapter: str


class Start(Payload):
    rounds: int = Field(default=8, ge=1, le=12)


class Predict(Payload):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class Classify(Predict):
    threshold: float = Field(default=0.9, ge=0.25, le=1)


def split_rows(rows, count):
    """Seeded, stratified partition. Carry the offset across uneven label groups."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    rng = random.Random(42)
    shards = [[] for _ in range(count)]
    i = 0
    for group in groups.values():
        rng.shuffle(group)
        for row in group:
            shards[i % count].append(row)
            i += 1
    for shard in shards:
        rng.shuffle(shard)
    return shards


@dataclass
class Node:
    name: str
    chip: str
    seen: float
    rows: list | None = None
    sent: bool = False
    update: np.ndarray | None = None
    seconds: float = 0
    loss: float | None = None

    def online(self):
        return time.monotonic() - self.seen < IDLE_TTL


class Coordinator:
    def __init__(self, engine, train, runs, timeout, vpn_url):
        self.engine = engine
        self.train = train
        self.runs = Path(runs)
        self.timeout = timeout
        self.vpn_url = vpn_url
        self.nodes: dict[str, Node] = {}
        self.roster: dict[str, Node] = {}
        self.task = None
        self.received = asyncio.Event()
        self.status, self.error, self.run = "idle", None, None
        self.round, self.rounds, self.elapsed = 0, 8, 0
        self.history = []
        self.available_scores = []
        self.available_run, self.tuned = None, None
        self.restore()

    @property
    def active(self):
        return self.status in ("training", "evaluating")

    def restore(self):
        # A report becomes visible only after its corresponding weights are on disk.
        reports = sorted(self.runs.glob("*/report.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for path in reports:
            try:
                job = json.loads(path.read_text())
                if (job["revision"] != REVISION or job["bytes"] != self.engine.initial.nbytes
                        or job["samples"] != len(self.train) or job["run"] != path.parent.name):
                    continue
                tuned = self.engine.load(path.parent / "adapter.safetensors")
                if tuned.shape != self.engine.initial.shape or not np.isfinite(tuned).all():
                    continue
                self.rounds, self.elapsed, self.history = job["rounds"], job["elapsed"], job["history"]
                self.round, self.run, self.status = self.rounds, job["run"], "completed"
                self.available_run, self.tuned = self.run, tuned
                self.available_scores = self.history[-1]["scores"]
                return
            except Exception:
                logging.exception("No se pudo restaurar %s", path)

    def save(self, weights):
        folder = self.runs / self.run
        folder.mkdir(parents=True)
        self.engine.save(weights, folder / "adapter.safetensors")
        record = dict(self.state(), status="completed", available=True, available_run=self.run,
                      available_scores=self.history[-1]["scores"])
        temp = folder / "report.tmp"
        temp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2))
        temp.replace(folder / "report.json")
        self.tuned, self.available_run = weights, self.run
        self.available_scores = self.history[-1]["scores"]
        self.finish("completed", elapsed=record["elapsed"])

    def prune(self):
        self.nodes = {uid: n for uid, n in self.nodes.items()
                      if n.online() or (self.active and uid in self.roster)}

    def state(self):
        workers = []
        for uid, node in self.nodes.items():
            pending = self.status == "training" and uid in self.roster and node.update is None
            if pending and node.sent:
                status = "training"
            elif not node.online():
                status = "offline"
            elif node.loss is not None:
                status = "done"
            else:
                status = "ready"
            workers.append(dict(id=uid, name=node.name, chip=node.chip, status=status,
                                samples=len(node.rows or []), seconds=node.seconds, loss=node.loss))
        return dict(status=self.status, error=self.error, run=self.run, round=self.round,
                    vpn_url=self.vpn_url, mode="vpn" if self.vpn_url else "local",
                    rounds=self.rounds, elapsed=time.monotonic() - self.started if self.active else self.elapsed,
                    samples=len(self.train), bytes=self.engine.initial.nbytes, workers=workers,
                    history=self.history, available=self.tuned is not None,
                    available_run=self.available_run, available_scores=self.available_scores,
                    revision=REVISION)

    def poll(self, info):
        if info.revision != REVISION:
            raise HTTPException(409, "La revisión del modelo es diferente.")
        for value in (info.name, info.chip):
            if not value.strip() or not value.isprintable() or "<" in value or ">" in value:
                raise HTTPException(422, "Nombre de nodo o chip inválido.")
        if info.id not in self.nodes:
            self.prune()
            if len(self.nodes) >= MAX_NODES:
                raise HTTPException(409, "El clúster admite hasta ocho nodos.")
            self.nodes[info.id] = Node(info.name, info.chip, time.monotonic())
        node = self.nodes[info.id]
        node.seen = time.monotonic()
        if self.status != "training" or info.id not in self.roster or node.update is not None:
            return Response(status_code=204)
        node.sent = True
        return dict(run=self.run, round=self.round, rows=node.rows, adapter=self.encoded)

    def result(self, msg):
        node = self.roster.get(msg.id)
        if (self.status != "training" or msg.run != self.run or msg.round != self.round
                or not node or not node.sent or node.update is not None):
            raise HTTPException(409, "Actualización fuera de turno o duplicada.")
        try:
            raw = base64.b64decode(msg.adapter, validate=True)
        except (ValueError, binascii.Error):
            raise HTTPException(422, "Codificación de adaptador inválida.") from None
        if len(raw) != self.engine.initial.nbytes:
            raise HTTPException(422, "Tamaño de adaptador incorrecto.")
        values = np.frombuffer(raw, dtype="<f4")
        if not np.isfinite(values).all():
            raise HTTPException(422, "El adaptador contiene valores no finitos.")
        node.update, node.seen = values, time.monotonic()
        node.seconds, node.loss = msg.seconds, msg.loss
        if all(n.update is not None for n in self.roster.values()):
            self.received.set()
        return {"ok": True}

    def start(self, rounds):
        if self.active:
            raise HTTPException(409, "Ya hay un entrenamiento en curso.")
        self.prune()
        if not self.nodes or len(self.train) < len(self.nodes):
            raise HTTPException(409, "Se necesita al menos un nodo y un ejemplo por nodo.")
        self.roster = self.nodes.copy()
        shards = split_rows(self.train, len(self.roster))
        for node, rows in zip(self.roster.values(), shards):
            node.rows, node.loss, node.seconds = rows, None, 0
        self.run = secrets.token_hex(16)
        self.started = time.monotonic()
        self.round, self.rounds, self.history = 0, rounds, []
        self.status, self.error = "evaluating", None
        self.task = asyncio.create_task(self.train_rounds())
        return self.state()

    def finish(self, status, error=None, *, elapsed=None):
        self.elapsed = time.monotonic() - self.started if elapsed is None else elapsed
        self.status, self.error = status, error
        for node in self.roster.values():
            node.update = None
        self.encoded = ""

    def stop(self):
        if self.active:
            self.task.cancel()
            self.finish("stopped")
        return self.state()

    async def train_rounds(self):
        try:
            weights = self.engine.initial
            for step in range(self.rounds + 1):
                self.status = "evaluating"
                metrics = await self.engine.evaluate(weights)
                if asyncio.current_task() is not self.task or not self.active:
                    return
                # Invalid numeric results must never break serialization of /api/state.
                json.dumps(metrics, allow_nan=False)
                self.history.append(dict(round=step, **metrics))
                if step == self.rounds:
                    break
                self.round = step + 1
                self.encoded = base64.b64encode(weights.astype("<f4", copy=False).tobytes()).decode()
                self.received.clear()
                for node in self.roster.values():
                    node.update, node.sent, node.loss, node.seconds = None, False, None, 0
                self.status = "training"
                async with asyncio.timeout(self.timeout):
                    await self.received.wait()
                nodes = list(self.roster.values())
                weights = np.average([n.update for n in nodes], axis=0,
                                     weights=[len(n.rows) for n in nodes]).astype("<f4")
            self.save(weights)
        except TimeoutError:
            missing = ", ".join(n.name for n in self.roster.values() if n.update is None)
            self.finish("failed", f"Se agotó el tiempo de espera para {missing}. Volvé a entrenar.")
        except Exception:
            logging.exception("Error en el entrenamiento")
            self.finish("failed", "No se pudo completar el entrenamiento. Revisá la terminal.")


def optional_api(name):
    """A missing checkout is optional. A missing dependency of installed code is an error."""
    package = f"nexo.{name}"
    try:
        return importlib.import_module(package + ".api")
    except ModuleNotFoundError as exc:
        if exc.name != package:
            raise
        return None


def create_app(engine, train: list[dict], token: str, runs: Path, *, timeout=60, vpn_url=None):
    if not token.strip():
        raise ValueError("Se requiere un token para los nodos.")
    cluster = Coordinator(engine, train, runs, timeout, vpn_url)

    @asynccontextmanager
    async def lifespan(app):
        yield
        cluster.stop()
        if cluster.task:
            with suppress(asyncio.CancelledError):
                await cluster.task

    admin = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    workers = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    admin.state.workers = workers
    admin.state.training_lock = lock = asyncio.Lock()
    admin.state.cluster = cluster
    admin.state.pipeline_vpn = None
    capabilities = {"resume": False, "product": False, "pipeline": False}

    def snapshot():
        return dict(cluster.state(), capabilities=capabilities)

    @admin.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        if (not request.client or request.client.host not in {"127.0.0.1", "::1"}
                or not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?", host)):
            return JSONResponse({"detail": "El panel es local."}, 403)
        if request.method == "POST" and not request.scope["path"].startswith("/worker/"):
            if request.headers.get("x-nexo") != "1":
                return JSONResponse({"detail": "Falta la cabecera X-Nexo."}, 403)
            if not valid_size(request, 8192):
                return JSONResponse({"detail": "Solicitud demasiado grande."}, 413)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    @workers.middleware("http")
    async def protect(request: Request, call_next):
        supplied = request.headers.get("authorization", "").encode()
        if not secrets.compare_digest(supplied, f"Bearer {token}".encode()):
            return JSONResponse({"detail": "Token de nodo inválido."}, 401)
        if request.method == "POST" and not valid_size(request, 8192 + 4 * ((engine.initial.nbytes + 2) // 3)):
            return JSONResponse({"detail": "Tamaño de solicitud inválido."}, 413)
        return await call_next(request)

    @workers.exception_handler(RequestValidationError)
    @admin.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Parámetros inválidos."}, 422)

    @workers.post("/poll")
    async def poll(info: Poll):
        return cluster.poll(info)

    @workers.post("/result")
    async def result(msg: Result):
        return cluster.result(msg)

    @admin.get("/api/state")
    async def state():
        return snapshot()

    @admin.post("/api/start")
    async def start(settings: Start):
        if lock.locked():
            raise HTTPException(409, "Ya hay un entrenamiento en curso.")
        await lock.acquire()
        try:
            cluster.start(settings.rounds)
        except BaseException:
            lock.release()
            raise
        # Also runs if the task was cancelled before its first instruction.
        cluster.task.add_done_callback(lambda _: lock.release())
        return snapshot()

    @admin.post("/api/stop")
    async def stop():
        cluster.stop()
        if cluster.task:
            with suppress(asyncio.CancelledError):
                await cluster.task
        return snapshot()

    @admin.post("/api/predict")
    async def predict(query: Predict):
        run, tuned = cluster.available_run, cluster.tuned
        base = await engine.predict(engine.initial, query.text)
        adapted = await engine.predict(tuned, query.text) if tuned is not None else None
        return dict(base=base, tuned=adapted, available_run=run)

    @admin.post("/api/classify")
    async def classify(query: Classify):
        # The caller handles fallback. Never forward a user's text to a provider.
        run, tuned = cluster.available_run, cluster.tuned
        if tuned is None:
            return dict(route="fallback", label=None, reason="no_adapter")
        result = await engine.predict(tuned, query.text)
        take = result["confidence"] >= query.threshold
        return dict(route="local" if take else "fallback",
                    label=result["label"] if take else None,
                    confidence=result["confidence"], run=run)

    @admin.get("/api/adapter")
    async def adapter():
        if cluster.available_run is None:
            raise HTTPException(404, "Todavía no hay un adaptador entrenado.")
        return FileResponse(cluster.runs / cluster.available_run / "adapter.safetensors",
                            media_type="application/octet-stream", filename="adapter.safetensors")

    product = optional_api("product")
    if product:
        product.install(admin, runs=Path(runs))
        capabilities["product"] = True
    pipeline = optional_api("pipeline")
    if pipeline:
        app = pipeline.install(admin, runs=Path(runs), token=token)
        if not callable(app):
            raise TypeError("El motor por capas debe devolver una aplicación ASGI.")
        admin.state.pipeline_vpn = app
        capabilities["pipeline"] = True

    admin.mount("/worker", workers)
    admin.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return admin


def valid_size(request, limit):
    length = request.headers.get("content-length", "")
    return length.isdecimal() and len(length) <= 10 and int(length) <= limit


def worker_app(app):
    """Only expose the worker protocols on the VPN interface."""
    vpn = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    vpn.mount("/worker", app.state.workers)
    if app.state.pipeline_vpn is not None:
        vpn.mount("/pipeline", app.state.pipeline_vpn)
    return vpn
