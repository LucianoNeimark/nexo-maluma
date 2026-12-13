"""Run owner for the admin API. Keep the model, including evaluation, out of process."""
import asyncio
import os
import secrets
import time

import numpy as np

from . import checkpoint, tasks
from .manifest import SEED
from .session import Pipeline, batch
from .transport import NAME, machine_id

IDLE_SECONDS = 30


def probabilities(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


async def evaluate(pipe, rows):
    correct, total_loss = 0, 0.
    width = pipe.layout.max_batch
    for start in range(0, len(rows), width):
        inputs = batch(rows[start:start + width])
        targets = inputs[2]
        logits = await pipe.forward(inputs)
        correct += int((logits.argmax(axis=1) == targets).sum())
        log_z = np.logaddexp.reduce(logits.astype(np.float64), axis=1)
        total_loss += float((log_z - logits[np.arange(len(targets)), targets]).sum())
    return dict(correct=correct, total=len(rows), accuracy=correct / len(rows),
                loss=total_loss / len(rows))


def topology():
    names = os.getenv("NEXO_SPLIT_NODES", "local,local,local").split(",")
    nodes = [None if name == "local" else name for name in names]
    remote = [node for node in nodes if node is not None]
    if (not 1 <= len(nodes) <= 3 or len(set(remote)) != len(remote)
            or any(not NAME.fullmatch(n) for n in remote)
            or (remote and (nodes[len(nodes) // 2] or len(remote) != len(nodes) - 1))):
        raise ValueError("Topología inválida. Usá local, A,local o A,local,C.")
    if os.getenv("NEXO_SPLIT_14B"):
        from .large import CUTS
        if len(nodes) != 3 or len(remote) != 2 or os.getenv("NEXO_SPLIT_CUTS"):
            raise ValueError("Qwen 14B requiere tres Mac y los cortes de capacidad predeterminados.")
        return nodes, CUTS.copy()
    cuts = list(range(0, 25, 24 // len(nodes)))
    if raw := os.getenv("NEXO_SPLIT_CUTS"):
        cuts = [int(c) for c in raw.split(",")]
        if (len(cuts) != len(nodes) + 1 or cuts[0] != 0 or cuts[-1] != 24
                or cuts != sorted(set(cuts))):
            raise ValueError("Cortes incompatibles con las etapas.")
    return nodes, cuts


def mode(nodes, peers):
    if not any(nodes):
        return "local_processes"
    ids = [peers.get(n, {}).get("machine") if n else machine_id() for n in nodes]
    if None in ids or "0" * 32 in ids:
        return None
    if len(set(ids)) == len(nodes):
        return "physical_macs"
    if len(set(ids)) == 1:
        return "local_processes"
    return None


class Engine:
    def __init__(self, runs, hub):
        self.runs, self.hub = runs, hub
        self.folder = runs / "pipeline" / "checkpoints"
        self.nodes, self.cuts = topology()
        self.saved = checkpoint.latest(self.folder, cuts=self.cuts)
        self.last = self.saved
        self.busy = self.serving = self.stopping = False
        self.error = self.pipe = None
        # Inference owns a separate, read-only session. Training processes
        # still shut down at the end of every run, before releasing the lock.
        self.training_lock = None
        self._warm = self._watcher = None
        self._deadline = 0.
        self._draining = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._reset(self.saved)
        self.status = ("idle" if not self.saved else
                       "stopped" if self.saved.summary()["resumable"] else "completed")

    def _reset(self, saved):
        self.saved = saved
        p = saved.plan if saved else {}
        self.run = p.get("run")
        self.task_id = p.get("task_id")
        self.rounds = p.get("rounds", 8)
        self.history = saved.history if saved else []
        self.metrics = dict(step=p.get("step", 0), tokens_s=None, transfer_bytes=None,
                            loss=p.get("loss"), parity_passed=None, mode=None)
        self.stages = [dict(index=i, node=node or f"local-{i}", status="idle", peak_mib=None,
                            to=self.cuts[i+1]-1, **{"from": self.cuts[i]})
                       for i, node in enumerate(self.nodes)]
        self.pipe = None

    def state(self):
        peers = self.hub.nodes()
        self.metrics["mode"] = mode(self.nodes, peers)
        stages = [row.copy() for row in self.stages]
        for i, node in enumerate(self.nodes):
            if node and node not in peers:
                stages[i]["status"] = "offline"
            elif not self.busy and stages[i]["status"] == "idle":
                stages[i]["status"] = "ready"
        workers = [dict(name=row["node"], id=row["node"], status=row["status"],
                        chip=None, samples=0, seconds=row.get("compute_s", 0), loss=None)
                   for row in stages]
        return dict(run=self.run, task_id=self.task_id, round=len(self.history), rounds=self.rounds,
                    status=self.status, workers=workers, stages=stages, error=self.error,
                    history=self.history, metrics=self.metrics.copy(),
                    checkpoint=self.saved.summary() if self.saved else None)

    def _ready(self):
        if self.busy or self.serving:
            raise RuntimeError("El motor por capas está ocupado.")
        peers = self.hub.nodes()
        if any(name and name not in peers for name in self.nodes):
            raise RuntimeError("Falta una etapa. Conectá los nodos antes de iniciar.")
        detected = mode(self.nodes, peers)
        if detected is None or (self.cuts[-1] == 48 and detected != "physical_macs"):
            raise RuntimeError("No se pudo verificar la distribución de equipos.")

    def _start(self, data, rounds, saved=None):
        self._ready()
        if self.cuts[-1] == 48:
            from .encoding import encode
            for rows in (data.train, data.eval, data.test):
                for j in range(0, len(rows), 160):
                    if max(map(len, encode([row["text"] for row in rows[j:j+160]]))) > 128:
                        raise ValueError("Qwen 14B admite hasta 128 tokens por ejemplo.")
        self._reset(saved)
        self.data, self.task_id = data, data.task_id
        self.run = self.run or secrets.token_hex(16)
        self.rounds, self.status, self.busy = rounds, "training", True
        self.error, self.stopping = None, False

    def prepare(self, data, rounds):
        self._start(data, rounds)

    def resume(self, checkpoint_id):
        saved = checkpoint.load(self.folder, checkpoint_id)
        p = saved.plan
        if (not self.saved or self.saved.key != saved.key or not saved.summary()["resumable"]
                or self.cuts != p["cuts"]):
            raise RuntimeError("Checkpoint vencido, finalizado o con otros cortes.")
        data = tasks.load(self.runs, p["task_id"])
        if data.digest != p["digest"] or len(data.train) != p["rows"]:
            raise ValueError("Los datos cambiaron.")
        self._start(data, p["rounds"], saved)

    def stop(self):
        self.stopping = True

    def _session(self, saved, timeout=60):
        return Pipeline(self.cuts, run=saved.plan["run"] if saved else self.run,
                        hub=self.hub, nodes=self.nodes, saved=saved, timeout=timeout,
                        replicas=self.runs / "pipeline-replica")

    async def train(self):
        try:
            await self.close_inference()
            if self.stopping:
                self.status = "stopped"
                return
            async with self._session(self.saved) as pipe:
                self.pipe = pipe
                self.stages = pipe.stats
                await self._epochs(pipe)
            self.status = "completed" if len(self.history) == self.rounds else "stopped"
        except asyncio.CancelledError:
            self.status = "stopped"
            raise
        except Exception as exc:
            self.status = "failed"
            self.error = f"Corrida interrumpida ({type(exc).__name__}). Verificá etapas y checkpoint."
        finally:
            self.pipe = None
            self.busy = False

    async def _epochs(self, pipe):
        p = self.saved.plan if self.saved else {}
        cursor = p.get("cursor", 0)
        rng = np.random.default_rng(SEED)
        if self.saved:
            rng.bit_generator.state = p["rng"]
        rows = self.data.train
        started = time.perf_counter()
        while len(self.history) < self.rounds and not self.stopping:
            # Keep the state BEFORE permutation until this epoch has been consumed.
            before = rng.bit_generator.state
            order = rng.permutation(len(rows))
            while cursor < len(rows) and not self.stopping:
                self.status = "training"
                selected = [rows[i] for i in order[cursor:cursor+8]]
                result = await pipe.train_step(selected)
                loss = float(result["loss"].mean())
                cursor += len(selected)
                history = self.history.copy()
                end = cursor == len(rows)
                if end:
                    self.status = "evaluating"
                    entry = await evaluate(pipe, self.data.eval)
                    entry.update(round=len(history) + 1, step=pipe.step, train_loss=loss)
                    # Product calibrates on eval first. Keep held-out messages out of
                    # training passes and test scores out of the checkpoint.
                    history.append(entry)
                saved = await pipe.commit(
                    self.folder, history, round=len(history), rounds=self.rounds,
                    task_id=self.task_id, digest=self.data.digest, rows=len(rows), loss=loss,
                    rng=rng.bit_generator.state if end else before, cursor=0 if end else cursor)
                self.saved = self.last = saved
                self.history = history
                self.metrics.update(step=pipe.step, loss=loss, transfer_bytes=pipe.transfer_bytes,
                                    tokens_s=pipe.tokens / (time.perf_counter() - started))
            cursor = 0

    def _current(self):
        pipe = self._warm
        return (pipe is not None and self.last is not None and pipe.saved.key == self.last.key
                and self.nodes == pipe.nodes and self.cuts == pipe.cuts and pipe.sessions_current())

    async def _watch(self, pipe, release):
        """Retire unused stages promptly if another engine takes the shared lock."""
        try:
            while not release.is_set():
                try:
                    await asyncio.wait_for(release.wait(), timeout=.25)
                except TimeoutError:
                    if not self.serving and (
                        self.busy or (self.training_lock and self.training_lock.locked())
                        or time.monotonic() >= self._deadline or not self._current()
                    ):
                        break
        finally:
            self._warm = None
            await pipe.__aexit__(None, None, None)

    async def _discard(self):
        watcher = self._watcher
        if watcher is not None:
            self._release.set()
            try:
                await asyncio.shield(watcher)
            finally:
                if watcher.done() and self._watcher is watcher:
                    self._watcher = None

    async def close_inference(self):
        """Wait out any in-flight forward before closing its subprocesses."""
        self._draining += 1
        try:
            await self._idle.wait()
            await self._discard()
        finally:
            self._draining -= 1

    async def classify(self, text, threshold):
        fallback = dict(route="fallback", confidence=None, label=None, run=None)
        if self.serving or self.busy or self._draining:
            return fallback
        try:
            self._ready()
        except RuntimeError:
            await self._discard()
            return fallback
        self.serving = True
        self._idle.clear()
        keep = False
        try:
            if not self.last or self.last.plan["cuts"] != self.cuts:
                return fallback
            # Revalidate on every request, including cache hits. A damaged
            # checkpoint must not be hidden by a resident copy of its weights.
            saved = await asyncio.to_thread(checkpoint.load, self.folder, self.last.key)
            if not self._current() or time.monotonic() >= self._deadline:
                await self._discard()
                pipe = self._session(saved, timeout=10)
                await pipe.__aenter__()
                self._warm = pipe
                self._release = asyncio.Event()
                self._watcher = asyncio.create_task(self._watch(pipe, self._release))
            if not self._current():
                return fallback
            logits = await self._warm.forward(batch([dict(text=text, label=tasks.LABELS[0])]))
            if not self._current():
                return fallback
            scores = probabilities(logits)[0]
            confidence = float(scores.max())
            local = confidence >= threshold
            # A 14B shard is too large to keep idle on a shared Mac.
            keep = self.cuts[-1] == 24 and IDLE_SECONDS > 0
            self._deadline = time.monotonic() + IDLE_SECONDS
            return dict(route="local" if local else "fallback", run=saved.plan["run"],
                        confidence=confidence, label=tasks.LABELS[int(scores.argmax())] if local else None)
        except Exception:
            return fallback
        finally:
            try:
                if not keep:
                    await self._discard()
            finally:
                self.serving = False
                self._idle.set()
