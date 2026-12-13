"""Pilot with one local admin, a fixed roster, and three workers."""
import asyncio
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sys
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

if __package__:
    from .motor import ROOT, Motor
    from . import red, nodo
    from .repositorio import inspect_repo, make_patch
else:
    from motor import ROOT, Motor
    import red
    import nodo
    from repositorio import inspect_repo, make_patch


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Start(Body):
    mode: Literal["private", "federated", "community"]
    rounds: int = Field(ge=1, le=12)
    budget: int = Field(ge=0)
    sponsor: Literal["project", "node1", "node2", "node3"] = "project"


class Query(Body):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    text: str = Field(min_length=1, max_length=300)


class Poll(Body):
    local_data: bool = False
    mode: Literal["private", "community", "federated"] | None = None
    slot: int | None = Field(default=None, ge=0, le=2)


class Result(Body):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    slot: int = Field(ge=0, le=2)
    round: int = Field(ge=1, le=12)
    samples: int = Field(ge=1, le=160)
    adapter: str


class Platform:
    def __init__(self, repo, output, port, endpoint, vpn_mode=None, isolated=False, *, shared=None, lock=None,
                 require_local_data=False):
        self.folder, self.port, self.endpoint = repo, port, endpoint
        self.repo = inspect_repo(repo)
        self.project_key = hashlib.sha256(os.fsencode(repo.absolute())).hexdigest()[:16]
        self.home = output / self.project_key / self.repo["revision"]
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.runs = sorted([json.loads(p.read_text()) for p in self.home.glob("*/report.json")],
                           key=lambda r: r["started"], reverse=True)
        self.tokens = tuple(secrets.token_urlsafe(32) for _ in red.SHARDS)
        self.vpn_mode = vpn_mode
        if require_local_data and vpn_mode != "federated":
            raise ValueError("Los lotes propios requieren una red federada.")
        self.require_local_data = require_local_data
        self.isolated = isolated
        self.seen = [-100.0 for _ in red.SHARDS]
        self.prefix = "/empresas" if shared else ""
        self.training_lock = lock
        self.pool = shared.pool if shared else ThreadPoolExecutor(max_workers=1)
        self.engine = Motor(copy.copy(shared.model)) if shared else None
        self.task = self.active = None
        self.delivered = set()
        self.pending = {}
        self.updates = {}
        self.received = asyncio.Event()
        self.stop = False

    async def compute(self, call, *args):
        return await asyncio.get_running_loop().run_in_executor(self.pool, call, *args)

    async def ensure_model(self):
        if self.engine is None:
            self.engine = await self.compute(Motor)

    def accounts(self):
        if any(r.get("project") != self.repo["revision"]
               or r.get("project_key", self.project_key) != self.project_key for r in self.runs):
            raise HTTPException(409, "El historial contiene resultados de otro proyecto.")
        try:
            return red.accounts(self.runs)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    def state(self):
        if self.active:
            self.active["seconds"] = round(time.monotonic() - self.start_time, 2)
        book = self.accounts()
        return dict(repo=self.repo, balance=book["project"]["balance"], accounts=list(book.values()),
                    runs=self.runs,
                    active=self.active, vpn_mode=self.vpn_mode, require_local_data=self.require_local_data,
                    online=[time.monotonic() - t < 8 for t in self.seen])

    def start(self, spec):
        if self.active:
            raise HTTPException(409, "Hay un entrenamiento en curso.")
        if self.vpn_mode and spec.mode != self.vpn_mode:
            raise HTTPException(409, "La red VPN está configurada para otra modalidad.")
        if spec.sponsor != "project" and (self.vpn_mode or spec.mode != "community"):
            raise HTTPException(422, "Solo la comunidad local permite cambiar el perfil que paga.")
        try:
            if inspect_repo(self.folder)["sha256"] != self.repo["sha256"]:
                raise ValueError("El proyecto cambió. Volvé a abrirlo.")
            cost = red.quote(spec.mode, spec.rounds, spec.budget, self.accounts()[spec.sponsor]["balance"])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if not self.vpn_mode:
            self.tokens = tuple(secrets.token_urlsafe(32) for _ in red.SHARDS)
        self.stop = False
        recipients = red.providers(spec.sponsor)
        nodes = [dict(name=red.ACCOUNTS[key] if spec.mode == "community" else name,
                      account=key, samples=None if self.require_local_data else count, round=0, credits=0)
                 for key, name, count in zip(recipients, red.NAMES[spec.mode], red.SHARDS)]
        self.active = dict(id=secrets.token_hex(16), status="running", mode=spec.mode,
                           round=0, rounds=spec.rounds, seconds=0, started=time.time(), credits=0,
                           nodes=nodes, history=[], error=None, project=self.repo["revision"],
                           project_key=self.project_key, sponsor=spec.sponsor,
                           data_source="local_files" if self.require_local_data else "synthetic",
                           transport="vpn" if self.vpn_mode else ("loopback" if self.isolated else "shared"), budget=spec.budget)
        self.start_time = time.monotonic()
        self.task = asyncio.create_task(self.run(cost))
        return self.state()

    def cancel(self):
        self.stop = True
        self.received.set()

    def poll(self, slot, config=None):
        if config is not None:
            expected = self.vpn_mode or (self.active and self.active["mode"])
            if (config.local_data != self.require_local_data or
                    (config.mode is not None and expected and config.mode != expected) or
                    (config.slot is not None and config.slot != slot)):
                raise HTTPException(422, "Revisá el puesto, la modalidad y el origen de los datos.")
        self.seen[slot] = time.monotonic()
        if not self.active or self.stop:
            return Response(status_code=410)
        if slot not in self.pending or slot in self.updates:
            return Response(status_code=204)
        self.delivered.add(slot)
        return self.pending[slot]

    def result(self, slot, msg):
        if (not self.active or self.stop or slot != msg.slot or slot not in self.pending or slot not in self.delivered
                or slot in self.updates or msg.id != self.active["id"]
                or msg.round != self.active["round"]):
            raise HTTPException(409, "Aporte duplicado o fuera de turno.")
        node = self.active["nodes"][slot]
        if msg.samples != node["samples"] and (
            not self.require_local_data or msg.round != 1
        ):
            raise HTTPException(422, "Cantidad de ejemplos incorrecta.")
        try:
            self.updates[slot] = red.decode(msg.adapter)
        except ValueError:
            raise HTTPException(422, "Aporte inválido.") from None
        node.update(round=msg.round, samples=msg.samples)
        if len(self.updates) == len(red.SHARDS):
            self.received.set()
        return {"ok": True}

    async def spawn(self, slot):
        return await asyncio.create_subprocess_exec(
            sys.executable, "-B", str(ROOT / "nodo.py"), "--url", self.endpoint,
            "--slot", str(slot+1), "--mode", self.active["mode"], "--once",
            env={**os.environ, "NEXO_NODE_TOKEN": self.tokens[slot]},
            stdin=asyncio.subprocess.DEVNULL, start_new_session=True)

    def commit(self, run):
        target = self.home / run["id"]
        target.mkdir(mode=0o700, exist_ok=True)
        tmp = target / "report.tmp"
        tmp.write_text(json.dumps(run, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
        tmp.replace(target / "report.json")

    async def run(self, cost):
        run = self.active
        processes = []
        finished = False
        try:
            await self.ensure_model()
            replicas = []
            if run["transport"] == "shared":
                # The single-thread executor serializes all MLX operations. Each worker
                # keeps its own prefix cache and always installs its job's adapter.
                replicas = [copy.copy(self.engine.model) for _ in red.SHARDS]
                for replica in replicas:
                    replica.cached = None
            if run["transport"] == "loopback":
                for i in range(len(red.SHARDS)):
                    if self.stop:
                        return
                    processes.append(await self.spawn(i))
            weights = self.engine.initial
            for step in range(run["rounds"] + 1):
                metrics = await self.compute(self.engine.evaluate, weights, step)
                if self.stop:
                    return
                run["history"].append(metrics)
                if step == run["rounds"]:
                    break
                run["round"] = step + 1
                self.received.clear()
                self.updates = {}
                self.delivered.clear()
                self.pending = {i:red.job(run, i, weights) for i in range(len(red.SHARDS))}
                for i, replica in enumerate(replicas):
                    task = self.poll(i)
                    update = await self.compute(nodo.train, replica, task, i, run["mode"])
                    if self.stop:
                        return
                    self.result(i, Result.model_validate(update))
                async with asyncio.timeout(120):
                    while not self.received.is_set():
                        if any(proc.returncode is not None for proc in processes):
                            raise RuntimeError("Nodo local desconectado.")
                        await self._pulse()
                if self.stop:
                    return
                self.pending.clear()
                weights = red.aggregate(self.updates, [n["samples"] for n in run["nodes"]])
            folder = self.home / run["id"]
            folder.mkdir(mode=0o700)
            path = folder / "adapter.safetensors"
            await self.compute(self.engine.save, weights, path)
            if self.stop:
                return
            run["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            finished = True
        except TimeoutError:
            run["error"] = "Faltan aportes. Revisá los tres nodos y volvé a iniciar."
        except Exception as exc:
            print(f"Entrenamiento interrumpido ({type(exc).__name__}).", flush=True)
            run["error"] = "Falló el entrenamiento. Revisá el motor y los nodos."
        finally:
            self.pending.clear()
            self.updates.clear()
            for proc in processes:
                if proc.returncode is None:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
            for proc in processes:
                try:
                    await asyncio.wait_for(proc.wait(), 5)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
            run["seconds"] = round(time.monotonic() - self.start_time, 2)
            run["status"] = "stopped" if self.stop else ("completed" if finished else "failed")
            if run["status"] == "completed":
                run["credits"] = cost
                for node in run["nodes"]:
                    node["credits"] = cost // len(red.SHARDS)
            try:
                self.commit(run)
            except OSError:
                run.update(status="failed", credits=0, error="No se pudo guardar el resultado.")
                for node in run["nodes"]:
                    node["credits"] = 0
            self.runs.insert(0, run)
            self.active = None

    async def _pulse(self):
        try:
            await asyncio.wait_for(self.received.wait(), 0.5)
        except TimeoutError:
            pass

    def completed(self, uid):
        for r in self.runs:
            if r["id"] == uid and r["status"] == "completed":
                return r
        raise HTTPException(404, "No hay un resultado completo con ese identificador.")

    def adapter(self, uid):
        run = self.completed(uid)
        path = self.home / uid / "adapter.safetensors"
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != run["sha256"]:
            raise HTTPException(409, "El adaptador falta o cambió desde el entrenamiento.")
        return path


def apps(p):
    @asynccontextmanager
    async def lifespan(_app):
        await p.ensure_model()
        try:
            yield
        finally:
            p.cancel()
            if p.task:
                await p.task
            if not p.prefix:
                p.pool.shutdown()

    admin = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    peers = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @admin.exception_handler(RequestValidationError)
    @peers.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Revisá el formato y los campos del pedido."}, 422)

    def valid_post(req, limit):
        length = req.headers.get("content-length", "")
        return (req.headers.get("content-type", "").split(";")[0] == "application/json"
                and length.isdigit() and len(length) < 9 and 0 < int(length) <= limit
                and "transfer-encoding" not in req.headers)

    @admin.middleware("http")
    async def protect(req: Request, call_next):
        host = req.headers.get("host", "").lower()
        if (host not in {f"127.0.0.1:{p.port}", f"localhost:{p.port}"} or
                req.headers.get("origin", "http://"+host) != "http://"+host
                or req.headers.get("sec-fetch-site") not in (None, "same-origin", "none")
                or (req.method == "POST" and (req.headers.get("x-nexo") != "1"
                                              or not valid_post(req, 8192)))):
            return JSONResponse({"detail": "Acceso local requerido."}, 403)
        response = await call_next(req)
        response.headers.update({
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
            "Referrer-Policy": "no-referrer",
        })
        return response

    @peers.middleware("http")
    async def authorize(req: Request, call_next):
        auth = req.headers.get("authorization", "").encode()
        slot = next((i for i, tok in enumerate(p.tokens)
                     if hmac.compare_digest(auth, ("Bearer "+tok).encode())), None)
        if slot is None:
            return Response(status_code=401)
        if not valid_post(req, 360000 if req.url.path == "/worker/result" else 128):
            return Response(status_code=413)
        req.state.slot = slot
        return await call_next(req)

    @peers.post("/worker/poll")
    async def poll(request: Request, body: Poll):
        return p.poll(request.state.slot, body)

    @peers.post("/worker/result")
    async def result(request: Request, body: Result):
        return p.result(request.state.slot, body)

    @admin.get("/api/state")
    async def state():
        return p.state()

    @admin.post("/api/start")
    async def start(spec: Start):
        lock = p.training_lock
        if lock is None:
            return p.start(spec)
        if lock.locked():
            raise HTTPException(409, "Ya hay un entrenamiento en Nexo.")
        await lock.acquire()
        try:
            state = p.start(spec)
        except BaseException:
            lock.release()
            raise
        p.task.add_done_callback(lambda _: lock.release())
        return state

    @admin.post("/api/stop")
    async def stop(body: Body):
        p.cancel()
        if p.task:
            await p.task
        return p.state()

    @admin.post("/api/predict")
    async def predict(q: Query):
        if not q.text.strip():
            raise HTTPException(422, "Escribí un mensaje.")
        path = p.adapter(q.id)
        return dict(id=q.id, **await p.compute(p.engine.predict, path, q.text))

    @admin.get("/api/runs/{uid}/{artifact}")
    async def download(uid: str, artifact: str):
        p.completed(uid)
        if artifact == "adapter":
            return FileResponse(p.adapter(uid), filename=f"nexo-{uid[:8]}.safetensors")
        if artifact == "report":
            return FileResponse(p.home / uid / "report.json", filename=f"resultado-{uid[:8]}.json")
        if artifact == "patch":
            p.adapter(uid)
            try:
                diff = make_patch(p.folder, p.repo, uid, p.port, p.prefix)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from None
            return Response(diff, media_type="text/plain", headers={
                "Content-Disposition": f'attachment; filename="nexo-{uid[:8]}.patch"'})
        raise HTTPException(404)

    admin.mount("/", StaticFiles(directory=ROOT / "panel", html=True))
    return admin, peers
