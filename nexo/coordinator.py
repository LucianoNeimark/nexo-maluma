"""One event loop owns the roster, training run and both HTTP listeners."""
import asyncio
import base64
import hashlib
import importlib
import json
import logging
import os
import re
import secrets
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .weights import MODEL, REVISION, ROOT
from .tasks import SPLIT_SEED, load_task
from .scheduler import Round, plan, partition_indices, split_rows
from .checkpoints import Checkpoints
from .worker import (CONTRIBUTIONS_HEADER, MAX_CONTRIBUTIONS_BYTES,
                     ContributionSnapshot, NodeCredentials)
from .node_location import detect_zone, zone_location
from .region import device_area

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


class Heartbeat(Payload):
    id: ID
    run: ID
    round: int = Field(ge=1, le=12)


class Result(Heartbeat):
    loss: float = Field(ge=0)
    seconds: float = Field(ge=0)
    adapter: str


class Resume(Payload):
    checkpoint_id: ID


class Promote(Payload):
    run: ID


class Participation(Payload):
    id: ID
    enabled: bool


class Start(Payload):
    task_id: ID | None = None
    rounds: int = Field(default=8, ge=1, le=12)


class Predict(Payload):
    task_id: ID | None = None
    candidate_run: ID | None = None
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class Classify(Predict):
    threshold: float = Field(default=0.9, ge=0.25, le=1)


@dataclass
class Node:
    name: str
    chip: str
    seen: float
    principal: str
    enabled: bool = True
    samples: int = 0
    seconds: float = 0
    loss: float | None = None
    local: bool = False
    location: dict | None = None
    slot: int = 0

    def online(self):
        return time.monotonic() - self.seen < IDLE_TTL

    def reset(self):
        self.samples = self.seconds = 0
        self.loss = None


def _write_record(path, record):
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        tmp = Path(stage) / "report.json"
        with tmp.open("x", encoding="utf-8") as f:
            json.dump(record, f, allow_nan=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)


class Coordinator:
    def __init__(self, engine, train, runs, timeout, vpn_url, *, leader=None, lease_seconds=None):
        self.engine = engine
        self.runs = Path(runs)
        self.timeout = timeout
        # v1 doesn't emit heartbeats. Leave time for clients with slow GPUs.
        self.lease_seconds = min(timeout * .6, 15) if lease_seconds is None else lease_seconds
        if not 0 < self.lease_seconds < timeout:
            raise ValueError("La reserva debe durar menos que el límite de inactividad.")
        self.vpn_url = vpn_url
        self.local_place = zone_location(detect_zone())
        self.leader = leader
        self.store = Checkpoints(self.runs, engine, leader=leader)
        self.default_data = (train, getattr(engine, "rows", []))
        self.dataset = self.dataset_for(None)
        self.nodes: dict[str, Node] = {}
        self.task = None
        self.work: Round | None = None
        self.parts = []
        self.checkpoint = None
        self.received = asyncio.Event()
        self.status, self.error, self.run = "idle", None, None
        self.round, self.rounds, self.elapsed = 0, 8, 0
        self.history = []
        self.available_scores = []
        self.available_run, self.tuned = None, None
        self.candidate_run, self.candidate = None, None
        self.restore()

    def dataset_for(self, task_id):
        return load_task(self.runs, task_id, *self.default_data)

    @property
    def active(self):
        return self.status in ("training", "evaluating")

    def assert_leader(self):
        if self.leader:
            self.leader.assert_current()

    def _select(self, dataset):
        # A previous result is usable only for strictly identical inputs.
        if dataset.fingerprint != self.dataset.fingerprint:
            self.dataset = dataset
            self.available_run = self.tuned = self.candidate_run = self.candidate = None
            self.available_scores = []
            self._restore_report()

    def _restore_report(self):
        reports = []
        for path in self.runs.glob("*/report.json"):
            with suppress(OSError):
                reports.append((path.lstat().st_mtime_ns, path))
        for _, path in sorted(reports, reverse=True):
            try:
                if (not re.fullmatch("[0-9a-f]{32}", path.parent.name)
                        or path.parent.is_symlink() or path.is_symlink()):
                    continue
                job = json.loads(path.read_text())
                json.dumps(job, allow_nan=False)
                if (job["status"] != "completed" or not 1 <= job["rounds"] <= 12
                        or job["elapsed"] < 0 or job["round"] != job["rounds"]
                        or [r["round"] for r in job["history"]] != list(range(job["rounds"] + 1))
                        or not isinstance(job["history"][-1]["scores"], list)):
                    continue
                if (job.get("task_id") != self.dataset.id or job["revision"] != REVISION
                        or job["bytes"] != self.engine.initial.nbytes
                        or job["samples"] != len(self.dataset.train) or job["run"] != path.parent.name):
                    continue
                if job.get("fingerprint") != self.dataset.fingerprint:
                    # v1 shipped only the built-in corpus and no task IDs.
                    if self.dataset.id is not None or "fingerprint" in job:
                        continue
                adapter = path.parent / "adapter.safetensors"
                if adapter.is_symlink():
                    continue
                if "adapter_sha256" in job and job["adapter_sha256"] != _digest(adapter):
                    continue
                tuned = self.engine.load(adapter)
                if tuned.shape != self.engine.initial.shape or not np.isfinite(tuned).all():
                    continue
                if not self.candidate_run:
                    self.candidate_run, self.candidate = job["run"], tuned
                    self.rounds, self.elapsed, self.history = job["rounds"], job["elapsed"], job["history"]
                    self.round, self.run, self.status = self.rounds, job["run"], "completed"
                if job.get("approved", self.dataset.id is None) is not True:
                    continue
                self.available_run, self.tuned = job["run"], tuned
                self.available_scores = job["history"][-1]["scores"]
                return
            except Exception:
                logging.warning("Se omitió un informe incompatible o incompleto.")

    def _validate_checkpoint(self, meta):
        dataset = self.dataset_for(meta["task_id"])
        parts = meta["partition_indices"]
        if (meta["fingerprint"] != dataset.fingerprint or meta["revision"] != REVISION
                or not 1 <= meta["partitions"] <= len(dataset.train)
                or parts != partition_indices(dataset.train, meta["partitions"])
                or [x["round"] for x in meta["history"]] != list(range(meta["round"] + 1))):
            raise ValueError("Los datos o el modelo cambiaron desde el checkpoint.")
        return dataset

    def restore(self):
        self._restore_report()
        last = self.store.latest()
        if not last:
            return
        meta, weights = last
        try:
            self._select(self._validate_checkpoint(meta))
        except (ValueError, KeyError, TypeError):
            self.error = "El último checkpoint no coincide con la tarea o el modelo disponible."
            return
        self.checkpoint = meta
        self.parts = meta["partition_indices"]
        if meta["round"] == meta["rounds"] and self.candidate_run == meta["run"]:
            return
        self._restore_progress(meta)
        self.status = "stopped"
        if self.round == self.rounds:
            # A crash after confirming the final round but before the report.
            self.save(weights)

    def _restore_progress(self, meta):
        self.run = meta["run"]
        self.round, self.rounds = meta["round"], meta["rounds"]
        self.parts = meta["partition_indices"]
        self.elapsed, self.history = meta["elapsed"], list(meta["history"])

    def save(self, weights):
        self.assert_leader()
        folder = self.runs / self.run
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        if folder.is_symlink():
            raise ValueError("Directorio de corrida inválido.")
        adapter = folder / "adapter.safetensors"
        with tempfile.TemporaryDirectory(dir=folder) as stage:
            tmp = Path(stage) / "adapter.safetensors"
            self.engine.save(weights, tmp)
            tmp.replace(adapter)
        # The synthetic v1 demo auto-publishes. Imported datasets require promotion.
        approved = self.dataset.id is None
        record = dict(self.state(), status="completed", candidate_run=self.run,
                      fingerprint=self.dataset.fingerprint, adapter_sha256=_digest(adapter), approved=approved)
        if approved:
            record.update(available=True, available_run=self.run, available_scores=self.history[-1]["scores"])
        self.assert_leader()
        _write_record(folder / "report.json", record)
        self.candidate_run, self.candidate = self.run, weights
        if approved:
            self._approve()
        self.finish("completed", elapsed=record["elapsed"])

    def _approve(self):
        self.available_run, self.tuned = self.candidate_run, self.candidate
        self.available_scores = self.history[-1]["scores"]

    def promote(self, run):
        if self.active or self.status != "completed" or run != self.candidate_run or run != self.run:
            raise HTTPException(409, "El candidato no está disponible.")
        self.assert_leader()
        path = self.runs / run / "report.json"
        try:
            report = json.loads(path.read_text())
            if (report["fingerprint"] != self.dataset_for(self.dataset.id).fingerprint
                    or report["adapter_sha256"] != _digest(path.parent / "adapter.safetensors")):
                raise ValueError
        except (OSError, ValueError, KeyError):
            raise HTTPException(409, "Los datos o el candidato cambiaron.") from None
        report.update(approved=True, available_run=run, available=True,
                      available_scores=self.history[-1]["scores"])
        _write_record(path, report)
        self._approve()

    def prune(self):
        if self.work:
            self.work.expire(time.monotonic())
        self.nodes = {uid: n for uid, n in self.nodes.items()
                      if n.online() or (self.work and uid in self.work.inflight)}

    def participation(self, settings):
        node = self.nodes.get(settings.id)
        if not node:
            raise HTTPException(404, "Ese proceso ya no está registrado.")
        node.enabled = settings.enabled
        if not node.enabled and self.work:
            self.work.withdraw(settings.id)

    def roster(self):
        # With heterogeneous GPUs, assigning a shard according to the arrival
        # order of poll requests makes a simple restart change the computation.
        # Prefer the durable device credential. v1 identifies only a process.
        return sorted((uid for uid, node in self.nodes.items() if node.enabled and node.online()),
                      key=lambda uid: (self.nodes[uid].principal, self.nodes[uid].chip, uid))

    def _node_status(self, uid, node):
        lease = self.work.inflight.get(uid) if self.work else None
        if lease and lease.delivered:
            return "training"
        if not node.enabled or not node.online():
            return "offline"
        return "done" if node.loss is not None else "ready"

    def _contributions(self, viewer):
        # No names, durable identities, model inputs or network details leave here.
        # Before the first round the previous run's counters may still be present.
        nodes = []
        for uid, node in self.nodes.items():
            status = self._node_status(uid, node)
            if self.round == 0 and status == "done":
                status = "ready"
            nodes.append(dict(slot=node.slot, mine=uid == viewer, status=status,
                              samples=node.samples if self.round else 0,
                              seconds=node.seconds if self.round else 0))
        try:
            value = ContributionSnapshot(phase=self.status, round=self.round, rounds=self.rounds,
                                         nodes=nodes).model_dump_json()
        except (ValueError, OverflowError):
            return None
        if len(value) <= MAX_CONTRIBUTIONS_BYTES and value.isascii() and value.isprintable():
            return value
        return None

    def state(self):
        workers = []
        for uid, node in self.nodes.items():
            status = self._node_status(uid, node)
            workers.append(dict(id=uid, name=node.name, chip=node.chip, status=status,
                                local=node.local, location=node.location,
                                enabled=node.enabled, device_id=None if node.principal == "legacy" else node.principal,
                                samples=node.samples, seconds=node.seconds, loss=node.loss))
        info = None
        if self.checkpoint:
            info = {k: self.checkpoint[k] for k in ("id", "round", "rounds", "partitions")}
            info["resumable"] = not self.active and info["round"] < info["rounds"]
        return dict(status=self.status, error=self.error, run=self.run, round=self.round,
                    vpn_url=self.vpn_url, mode="vpn" if self.vpn_url else "local",
                    rounds=self.rounds, elapsed=time.monotonic() - self.started if self.active else self.elapsed,
                    samples=len(self.dataset.train), bytes=self.engine.initial.nbytes, workers=workers,
                    history=self.history, available=self.tuned is not None, checkpoint=info,
                    task_id=self.dataset.id, candidate_run=self.candidate_run,
                    available_run=self.available_run, available_scores=self.available_scores,
                    generation=self.leader.generation if self.leader else 0, revision=REVISION)

    def poll(self, info, principal, *, local=False, location=None):
        if info.revision != REVISION:
            raise HTTPException(409, "La revisión del modelo es diferente.")
        for value in (info.name, info.chip):
            if not value.strip() or not value.isprintable() or "<" in value or ">" in value:
                raise HTTPException(422, "Nombre de nodo o chip inválido.")
        now = time.monotonic()
        if info.id not in self.nodes:
            self.prune()
            if len(self.nodes) >= MAX_NODES:
                raise HTTPException(409, "El clúster admite hasta ocho nodos.")
            # Keep the number until pruning, without renumbering other connections.
            occupied = {node.slot for node in self.nodes.values()}
            slot = next(i for i in range(1, MAX_NODES + 1) if i not in occupied)
            self.nodes[info.id] = Node(info.name, info.chip, now, principal, slot=slot)
        node = self.nodes[info.id]
        if node.principal != principal:
            raise HTTPException(403, "El identificador ya pertenece a otra credencial.")
        # Origin comes from the listener. Never infer a remote city from an IP,
        # the coordinator clock, or an unauthenticated client-supplied flag.
        node.local = local
        node.location = location
        node.seen = now
        if self.work and node.enabled:
            self.assert_leader()
            lease = self.work.poll(info.id, now)
            if lease:
                rows = [self.dataset.train[i] for i in self.parts[lease.index]]
                return dict(run=lease.job, round=self.round, rows=rows, adapter=self.encoded)
        return Response(status_code=204)

    def _assigned(self, msg, principal):
        node = self.nodes.get(msg.id)
        if (not self.work or not node or node.principal != principal or msg.round != self.round
                or not self.work.current(msg.id, msg.run, time.monotonic())):
            raise HTTPException(409, "Actualización fuera de turno o duplicada.")
        self.assert_leader()
        return node

    def heartbeat(self, msg, principal):
        node = self._assigned(msg, principal)
        now = time.monotonic()
        if not self.work.heartbeat(msg.id, msg.run, now):
            raise HTTPException(409, "La reserva ya venció.")
        node.seen = now

    def result(self, msg, principal):
        node = self._assigned(msg, principal)
        try:
            raw = base64.b64decode(msg.adapter, validate=True)
        except ValueError:
            raise HTTPException(422, "Codificación de adaptador inválida.") from None
        if len(raw) != self.engine.initial.nbytes:
            raise HTTPException(422, "Tamaño de adaptador incorrecto.")
        values = np.frombuffer(raw, dtype="<f4")
        if not np.isfinite(values).all():
            raise HTTPException(422, "El adaptador contiene valores no finitos.")
        now = time.monotonic()
        index = self.work.accept(msg.id, msg.run, values, now)
        if index is None:
            raise HTTPException(409, "La reserva ya venció.")
        node.seen, node.loss = now, msg.loss
        node.samples += len(self.parts[index])
        node.seconds += msg.seconds
        if self.work.complete:
            self.received.set()
        return {"ok": True}

    def start(self, rounds=None, task_id=None, checkpoint_id=None):
        if self.active:
            raise HTTPException(409, "Ya hay un entrenamiento en curso.")
        self.assert_leader()
        self.prune()
        roster = self.roster()
        if not roster:
            raise HTTPException(409, "Se necesita al menos un nodo disponible.")
        if checkpoint_id is None:
            try:
                dataset = self.dataset_for(task_id)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            if not dataset.train:
                raise HTTPException(409, "Se necesita al menos un ejemplo.")
            self._select(dataset)
            self.run = secrets.token_hex(16)
            self.parts = plan(dataset.train, len(roster))
            self.round, self.rounds, self.history, self.elapsed = 0, rounds, [], 0
            self.checkpoint = None
            weights = self.engine.initial
        else:
            if not self.checkpoint or self.checkpoint["id"] != checkpoint_id:
                raise HTTPException(409, "El checkpoint solicitado ya no está disponible.")
            try:
                last = self.store.latest()
                if not last or last[0]["id"] != checkpoint_id:
                    self.checkpoint = None
                    if last and last[0]["run"] == self.run and last[0]["task_id"] == self.dataset.id:
                        self._validate_checkpoint(last[0])
                        self.checkpoint = last[0]
                    raise ValueError
                meta, weights = last
                if meta["round"] >= meta["rounds"]:
                    raise ValueError
                dataset = self._validate_checkpoint(meta)
            except (ValueError, OSError, KeyError, TypeError):
                raise HTTPException(409, "El checkpoint está vencido, dañado o es incompatible.") from None
            self._select(dataset)
            self._restore_progress(meta)
        self.started = time.monotonic() - self.elapsed
        self.status, self.error = "evaluating", None
        self.task = asyncio.create_task(self.train_rounds(weights))
        return self.state()

    def finish(self, status, error=None, *, elapsed=None):
        if elapsed is not None:
            self.elapsed = elapsed
        elif self.active:
            self.elapsed = time.monotonic() - self.started
        self.status, self.error = status, error
        self.work, self.encoded = None, ""

    def stop(self):
        if self.active:
            self.task.cancel()
            self.finish("stopped")
        return self.state()

    async def evaluate(self, weights, **audit):
        if self.dataset.id is None:
            metrics = await self.engine.evaluate(weights)
        else:
            metrics = await self.engine.evaluate_rows(weights, self.dataset.eval)
        if not self.active or self.task is not asyncio.current_task():
            raise asyncio.CancelledError
        json.dumps(metrics, allow_nan=False)
        self.history.append(dict(round=self.round, **metrics, **audit))

    async def train_rounds(self, weights):
        try:
            resumed = bool(self.history)
            if not resumed:
                await self.evaluate(weights)
            while self.round < self.rounds:
                self.assert_leader()
                self.round += 1
                self.encoded = base64.b64encode(weights.astype("<f4", copy=False).tobytes()).decode()
                self.received.clear()
                self.prune()
                for node in self.nodes.values():
                    node.reset()
                self.work = work = Round(self.parts, self.roster(), self.run, time.monotonic(),
                                         self.lease_seconds, self.timeout, resumed=resumed)
                self.status = "training"
                # Expired leases return to the queue on the next poll. Heartbeats
                # and accepted contributions renew the no-progress deadline.
                while not work.complete:
                    remaining = work.idle_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    try:
                        async with asyncio.timeout(remaining):
                            await self.received.wait()
                    except TimeoutError:
                        continue
                self.work, self.status = None, "evaluating"
                weights = work.aggregate()
                await self.evaluate(weights, samples=sum(map(len, self.parts)),
                                    partitions=len(work.accepted), attempts=sum(work.attempts),
                                    contributions=[{"partition": i, "worker": work.owners[i],
                                                    "samples": len(part), "attempts": work.attempts[i]}
                                                   for i, part in enumerate(self.parts)])
                meta = dict(run=self.run, task_id=self.dataset.id, fingerprint=self.dataset.fingerprint,
                            revision=REVISION, model=MODEL, seed=SPLIT_SEED, round=self.round,
                            rounds=self.rounds, partitions=len(self.parts), partition_indices=self.parts,
                            generation=self.leader.generation if self.leader else 0,
                            history=self.history, elapsed=time.monotonic() - self.started)
                self.checkpoint = self.store.save(weights, meta)
            self.save(weights)
        except TimeoutError:
            self.finish("failed", "No hubo progreso. Reconectá los nodos y retomá el último checkpoint.")
        except Exception:
            logging.exception("Error en el entrenamiento")
            self.finish("failed", "No se pudo completar el entrenamiento. Revisá la terminal.")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def optional_api(name):
    """A missing checkout is optional. A missing dependency of installed code is an error."""
    package = f"nexo.{name}"
    try:
        return importlib.import_module(package + ".api")
    except ModuleNotFoundError as exc:
        if exc.name not in (package, package + ".api"):
            raise
        return None


def create_app(engine, train: list[dict], token: str, runs: Path, *, timeout=60, vpn_url=None, leader=None, lease_seconds=None, business_port=None):
    if not token.strip():
        raise ValueError("Se requiere un token para los nodos.")
    cluster = Coordinator(engine, train, runs, timeout, vpn_url, leader=leader, lease_seconds=lease_seconds)
    credentials = NodeCredentials(runs, token)

    business = None

    @asynccontextmanager
    async def lifespan(app):
        yield
        if business is not None:
            business.cancel()
            if business.task:
                await business.task
        cluster.stop()
        if cluster.task:
            with suppress(asyncio.CancelledError):
                await cluster.task

    admin = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    workers = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    admin.state.workers = workers
    admin.state.training_lock = lock = asyncio.Lock()
    admin.state.cluster = cluster
    admin.state.leader = leader
    admin.state.pipeline_vpn = None
    capabilities = {"resume": True, "product": False, "pipeline": False}

    def snapshot():
        data = dict(cluster.state(), capabilities=capabilities)
        if business is not None:
            run = business.active or next(iter(business.runs), None)
            if run:
                result = run["history"][-1] if run["history"] else {}
                data["community"] = dict(status=run["status"], round=run["round"],
                                         rounds=run["rounds"], correct=result.get("correct"),
                                         total=result.get("total"))
        return data

    @admin.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        if (not request.client or request.client.host not in {"127.0.0.1", "::1"}
                or not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?", host)):
            return JSONResponse({"detail": "El panel es local."}, 403)
        if request.method == "POST" and not request.scope["path"].startswith("/worker/"):
            try:
                cluster.assert_leader()
            except (OSError, RuntimeError, ValueError, KeyError):
                return JSONResponse({"detail": "Esta coordinadora perdió el liderazgo."}, 503)
            origin = request.headers.get("origin")
            if origin is not None and origin.lower() != f"{request.url.scheme}://{host}":
                return JSONResponse({"detail": "Usá el origen del panel."}, 403)
            if request.headers.get("x-nexo") != "1":
                return JSONResponse({"detail": "Falta la cabecera X-Nexo."}, 403)
            if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                return JSONResponse({"detail": "Se requiere JSON."}, 415)
            if not valid_size(request, 8192):
                return JSONResponse({"detail": "Solicitud demasiado grande."}, 413)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    @workers.middleware("http")
    async def protect(request: Request, call_next):
        principal = credentials.authenticate(request.headers.get("authorization", ""),
                                               vpn=request.scope.get("nexo_vpn", False))
        if principal is None:
            return JSONResponse({"detail": "Token de nodo inválido."}, 401)
        request.state.principal = principal
        if request.method == "POST" and not valid_size(request, 8192 + 4 * ((engine.initial.nbytes + 2) // 3)):
            return JSONResponse({"detail": "Tamaño de solicitud inválido."}, 413)
        return await call_next(request)

    @workers.exception_handler(RequestValidationError)
    @admin.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Parámetros inválidos."}, 422)

    @workers.post("/poll")
    async def poll(info: Poll, request: Request, response: Response):
        local = not request.scope.get("nexo_vpn", False)
        location = cluster.local_place if local else (
            device_area(request.headers.get("x-nexo-area"))
            or zone_location(request.headers.get("x-nexo-timezone"))
        )
        reply = cluster.poll(info, request.state.principal, local=local, location=location)
        if request.headers.getlist(CONTRIBUTIONS_HEADER) == ["1"]:
            value = cluster._contributions(info.id)
            if value is not None:
                # Idle polls return an explicit 204; job dicts use FastAPI's response.
                target = reply if isinstance(reply, Response) else response
                target.headers[CONTRIBUTIONS_HEADER] = value
        return reply

    @workers.post("/heartbeat")
    async def heartbeat(msg: Heartbeat, request: Request):
        cluster.heartbeat(msg, request.state.principal)
        return Response(status_code=204)

    @workers.post("/result")
    async def result(msg: Result, request: Request):
        return cluster.result(msg, request.state.principal)

    @admin.get("/api/state")
    async def state():
        return snapshot()

    async def launch(**settings):
        if lock.locked():
            raise HTTPException(409, "Ya hay un entrenamiento en curso.")
        await lock.acquire()
        try:
            cluster.start(**settings)
        except BaseException:
            lock.release()
            raise
        # Also runs if the task was cancelled before its first instruction.
        cluster.task.add_done_callback(lambda _: lock.release())
        return snapshot()

    @admin.post("/api/start")
    async def start(settings: Start):
        return await launch(**settings.model_dump())

    @admin.post("/api/resume")
    async def resume(settings: Resume):
        return await launch(**settings.model_dump())

    @admin.post("/api/participation")
    async def participation(settings: Participation):
        cluster.participation(settings)
        return snapshot()

    @admin.post("/api/promote")
    async def promote(settings: Promote):
        if lock.locked():
            raise HTTPException(409, "Hay un entrenamiento en curso.")
        async with lock:
            if capabilities["product"] and cluster.dataset.id is not None:
                # Fetch the verdict from the in-process product module. Never
                # rely on a browser flag or on a report from another run.
                transport = httpx.ASGITransport(app=admin, client=("127.0.0.1", 0),
                                                raise_app_exceptions=False)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1",
                                             trust_env=False) as reader:
                    response = await reader.get("/api/product/evaluation")
                try:
                    verdict = response.json() if response.status_code == 200 else None
                except ValueError:
                    verdict = None
                if (not isinstance(verdict, dict) or verdict.get("passed") is not True
                        or verdict.get("engine") != "fedavg" or verdict.get("split") != "test"
                        or verdict.get("run") != settings.run or verdict.get("task_id") != cluster.dataset.id):
                    raise HTTPException(409, "La validación final de ese candidato no está aprobada.")
            cluster.promote(settings.run)
            return snapshot()

    @admin.post("/api/stop")
    async def stop():
        cluster.stop()
        if cluster.task:
            with suppress(asyncio.CancelledError):
                await cluster.task
        return snapshot()

    def selected(query):
        if query.task_id is not None and query.task_id != cluster.dataset.id:
            raise HTTPException(409, "La tarea activa es otra.")
        if query.candidate_run is not None:
            if query.candidate_run != cluster.candidate_run:
                raise HTTPException(409, "El candidato solicitado no está disponible.")
            return cluster.candidate_run, cluster.candidate
        return cluster.available_run, cluster.tuned

    @admin.post("/api/predict")
    async def predict(query: Predict):
        run, tuned = selected(query)
        base = await engine.predict(engine.initial, query.text)
        adapted = await engine.predict(tuned, query.text) if tuned is not None else None
        return dict(base=base, tuned=adapted, available_run=run)

    @admin.post("/api/classify")
    async def classify(query: Classify):
        # The caller handles fallback. Never forward a user's text to a provider.
        run, tuned = selected(query)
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

    if business_port is not None:
        from empresas.integracion import install
        business = install(admin, engine, runs, business_port)
        capabilities["business"] = True

    if os.environ.get("NEXO_DRAFT_REPO"):
        from .drafts.api import install as install_drafts
        admin.state.draft_vpn = install_drafts(admin, runs=Path(runs), token=token)
        capabilities["drafts"] = True

    admin.mount("/worker", workers)
    admin.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return admin


def valid_size(request, limit):
    length = request.headers.get("content-length", "")
    return length.isdecimal() and len(length) <= 10 and int(length) <= limit


def worker_app(app):
    """Only expose the worker protocols on the VPN interface."""
    vpn = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    async def remote_workers(scope, receive, send):
        await app.state.workers(dict(scope, nexo_vpn=True), receive, send)

    vpn.mount("/worker", remote_workers)
    if app.state.pipeline_vpn is not None:
        vpn.mount("/pipeline", app.state.pipeline_vpn)
    if getattr(app.state, "draft_vpn", None) is not None:
        vpn.mount("/drafts/pipeline", app.state.draft_vpn)
    return vpn
