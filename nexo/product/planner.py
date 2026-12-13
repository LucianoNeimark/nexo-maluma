"""Local, capability-aware control plane. Engines still own weights, leases and locks."""
import asyncio
import json
import time
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import Field

from . import dynamics, parity
from .datasets import Payload, load_split
from .evaluation import _client
from .replacement import API
from .transitions import Monitor
from .world import ACTIVE, observation, plan, positive, workers

POLL_SECONDS = .6


class Preview(Payload):
    rounds: int = Field(default=8, ge=1, le=12)
    task_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class Play(Preview):
    measure_pipeline: bool = False
    task_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class Memory:
    """One group per runs directory. No texts, identifiers, names or addresses."""

    filename = ".nexo-timings.json"

    @staticmethod
    def valid(row):
        return (isinstance(row, dict) and set(row) == {"run", "key", "elapsed"}
                and positive(row["elapsed"]) and all(
                    isinstance(row[k], str) and len(row[k]) == 64
                    and all(c in "0123456789abcdef" for c in row[k]) for k in ("run", "key")))

    def __init__(self, runs: Path):
        self.path = runs / self.filename
        self.rows = {}
        self.writable = True
        try:
            if self.path.is_symlink() or self.path.stat().st_size > 256_000:
                raise ValueError
            values = json.loads(self.path.read_text(encoding="utf8"))
            if not isinstance(values, list):
                raise ValueError
            for row in values[-256:]:
                if not self.valid(row):
                    raise ValueError
                self.rows[row["run"]] = row
        except FileNotFoundError:
            pass
        except (OSError, ValueError, RecursionError):
            self.rows.clear()
            self.writable = False

    def learn(self, engine, state):
        self.record(observation(engine, state))

    def record(self, row):
        if not self.valid(row) or row["run"] in self.rows:
            return
        self.rows[row["run"]] = row
        if len(self.rows) > 256:
            del self.rows[next(iter(self.rows))]
        if not self.writable:
            return
        temp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=self.path.parent, delete=False) as fp:
                temp = Path(fp.name)
                json.dump(list(self.rows.values()), fp, allow_nan=False)
            temp.replace(self.path)
        except OSError:
            self.writable = False
            if temp:
                temp.unlink(missing_ok=True)


class RoundMemory(Memory):
    filename = ".nexo-dynamics.json"
    valid = staticmethod(dynamics.valid)


async def exchange(client, engine, route="state", body=None):
    url = API[engine] + "/" + route
    try:
        async with asyncio.timeout(8 if body is not None else 3):
            response = await client.get(url) if body is None else await client.post(url, json=body)
            if response.status_code in (409, 422):
                detail = response.json().get("detail")
                raise HTTPException(response.status_code, detail if isinstance(detail, str)
                                    else "The engine rejected the task. Check the run status.")
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or "status" not in data:
                raise ValueError
            return data
    except (TimeoutError, httpx.HTTPError, ValueError, OSError, RecursionError):
        raise HTTPException(503, "The engine did not respond. Check the run before retrying.") from None


class Group:
    def __init__(self, admin, runs):
        self.admin, self.runs = admin, runs
        self.memory = Memory(runs)
        self.traces = RoundMemory(runs)
        self.gate = asyncio.Lock()
        self.proof = None
        self.watch = None
        self.last = None
        self.started = deque(maxlen=256)  # Confirmed Play requests in this instance only.

    def training_busy(self):
        # Business jobs share this lock without changing either engine's status.
        # The engines remain responsible for acquiring it atomically at launch.
        lock = getattr(self.admin.state, "training_lock", None)
        return lock is not None and lock.locked()

    async def decide(self, request, client):
        size = 160  # synthetic example, preview only
        if request.task_id:
            try:
                size = len(await asyncio.to_thread(load_split, self.runs, request.task_id, "train"))
            except (ValueError, OSError):
                raise HTTPException(422, "The task is missing or has changed.") from None
        main = await exchange(client, "fedavg")
        caps = main.get("capabilities") or {}
        if not caps.get("product"):
            raise HTTPException(409, "This coordinator does not support custom tasks yet.")
        other = None
        if caps.get("pipeline"):
            other = parity.for_planning(await exchange(client, "pipeline"), self.proof)
        for engine, state in (("fedavg", main), ("pipeline", other)):
            if state:
                self.memory.learn(engine, state)
        choice = plan(main, other, size, request.rounds, self.memory.rows.values())
        if self.training_busy():
            reason = "The shared training resources are busy. Wait for the current job to finish."
            choice.update(engine=None, reason=reason)
            for option in choice["options"]:
                if option["eligible"]:
                    option.update(eligible=False, reason=reason)
        layout = parity.local_layout(other)
        choice["local_check"] = self.proof if layout and other.get("local_check") else None
        choice["can_verify"] = bool(layout and not choice["local_check"] and not self.training_busy()
                                    and getattr(self.admin.state, "training_lock", None) is not None)
        choice["saved"] = self.memory.writable and self.traces.writable
        return choice, (main, other)

    def retry_checkpoint(self, job, state):
        cp = state.get("checkpoint") or {}
        if (self.last is job and job["engine"] == "fedavg" and not job["retried"]
                and state.get("run") == job["run"] and state.get("task_id") == job["task_id"]
                and state["status"] == "failed" and cp.get("resumable")
                and (state.get("capabilities") or {}).get("resume") and workers(state)):
            return cp.get("id")
        return None

    async def follow(self, job, start_time=None, size=None, monitor=None):
        # A stale monitor must never resume someone else's job or an explicit stop.
        engine = job["engine"]
        try:
            async with _client(self.admin) as client:
                while self.last is job:
                    await asyncio.sleep(POLL_SECONDS)
                    state = await exchange(client, engine)
                    if (state.get("run"), state.get("task_id")) != (job["run"], job["task_id"]):
                        return
                    if monitor:
                        try:
                            await asyncio.to_thread(monitor.observe, state, list(self.traces.rows.values()))
                            if self.last is not job:
                                return
                            job["dynamics"] = monitor.report()
                            if (state["status"] == "completed" and monitor.row
                                    and len(monitor.row["elapsed"]) == state["rounds"]):
                                self.traces.record(monitor.row)
                        except (ImportError, AttributeError, LookupError, TypeError, ValueError, OSError, RecursionError):
                            # Optional telemetry must never disrupt recovery or the user's run.
                            monitor = None
                            job["dynamics"] = None
                    if state["status"] in ACTIVE:
                        continue
                    if engine == "pipeline" and start_time is not None and size:
                        state = parity.for_planning(state, self.proof)
                        state = dict(state, samples=size, elapsed=time.monotonic()-start_time)
                    self.memory.learn(engine, state)
                    checkpoint_id = self.retry_checkpoint(job, state)
                    if not checkpoint_id:
                        return
                    # A manual stop, resume or change of task may have happened while waiting.
                    async with self.gate:
                        current = await exchange(client, engine)
                        if self.training_busy() or self.retry_checkpoint(job, current) != checkpoint_id:
                            return
                        job["retried"] = True
                        await exchange(client, engine, "resume", {"checkpoint_id": checkpoint_id})
        except HTTPException:
            job["interrupted"] = True

    async def play(self, request):
        if self.gate.locked():
            raise HTTPException(409, "Nexo is already choosing an engine for this task.")
        async with self.gate, _client(self.admin) as client:
            choice, states = await self.decide(request, client)
            if not choice["engine"]:
                raise HTTPException(409, choice["reason"])
            if request.task_id in self.started or any(
                    s and s.get("task_id") == request.task_id and s.get("run") for s in states):
                raise HTTPException(409, "This task has already started. Check its result or resume from the saved checkpoint.")
            if request.measure_pipeline:
                if not choice["local_check"] or not choice["options"][1]["eligible"]:
                    raise HTTPException(409, "Verify the local stages before timing Pipeline.")
                choice.update(engine="pipeline", reason="Manual Pipeline run with a verified local layout.")
            engine = choice["engine"]
            start_time = time.monotonic()
            state = await exchange(client, engine, "start", request.model_dump(exclude={"measure_pipeline"}))
            if not state.get("run") or state.get("task_id") != request.task_id:
                raise HTTPException(409, "The engine did not confirm the task. Check the run status before retrying.")
            self.started.append(request.task_id)
            if self.watch and not self.watch.done():
                self.watch.cancel()
            self.last = dict(engine=engine, run=state["run"], task_id=request.task_id,
                             retried=False, interrupted=False)
            monitor = None
            if (engine == "fedavg" and state.get("mode") == "local"
                    and (states[0].get("capabilities") or {}).get("resume")):
                try:
                    monitor = Monitor(self.runs, state)
                except (AttributeError, TypeError):
                    pass  # A malformed worker cannot undo a confirmed start.
            self.watch = asyncio.create_task(self.follow(self.last, start_time, choice["samples"], monitor))
            return {"plan": choice, "state": state}


def router(admin, runs):
    group = Group(admin, runs)
    routes = APIRouter()

    @routes.post("/plan")
    async def preview(request: Preview):
        async with _client(admin) as client:
            choice, _ = await group.decide(request, client)
        return dict(choice, last=group.last)

    @routes.post("/forecast")
    async def forecast(request: Payload):
        job = group.last or {}
        return dict(run=job.get("run"), dynamics=job.get("dynamics"))

    @routes.post("/verify-pipeline")
    async def verify_pipeline(request: Payload):
        lock = getattr(admin.state, "training_lock", None)
        if lock is None or group.gate.locked() or lock.locked():
            raise HTTPException(409, "Local verification requires an idle shared training slot.")
        async with group.gate, lock, _client(admin) as client:
            main = await exchange(client, "fedavg")
            if not (main.get("capabilities") or {}).get("pipeline"):
                raise HTTPException(409, "Pipeline is not installed.")
            cuts = parity.local_layout(await exchange(client, "pipeline"))
            if not cuts:
                raise HTTPException(409, "Only the standard two or three local stages can be verified here.")
            group.proof = None
            group.proof = await parity.verify(cuts)
            return group.proof

    @routes.post("/play")
    async def play(request: Play):
        return await group.play(request)

    return routes
