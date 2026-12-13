"""GPipe schedule. Only token IDs, boundary tensors and LoRA state reach the driver."""
import asyncio
import os
import secrets
import sys
import time
from contextlib import suppress
from pathlib import Path

import numpy as np

from . import checkpoint, manifest
from .encoding import encode
from .profile import MVP, profile
from .runtime import require, tensor
from .tasks import LABELS
from .transport import MAX_FRAME, machine_id, pack, unpack


def batch(rows):
    ids = encode([row["text"] for row in rows])
    width = max(map(len, ids))
    last = np.array([len(row) - 1 for row in ids], np.int32)
    x = np.array([row + [0] * (width - len(row)) for row in ids], np.int32)
    targets = np.array([LABELS.index(row["label"]) for row in rows], np.int32)
    return x, last, targets


async def together(jobs):
    """Drain in-flight RPCs before closing, including on a partial failure."""
    results = await asyncio.gather(*jobs, return_exceptions=True)
    for item in results:
        if isinstance(item, BaseException):
            raise item
    return results


class Process:
    def __init__(self):
        self.proc = None
        self.usable = False
        self.bytes = 0

    async def start(self, replicas):
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        env.pop("NEXO_TOKEN", None)
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "nexo.pipeline.runtime", str(replicas),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, env=env)
        self.usable = True

    async def call(self, meta, arrays, timeout):
        # No subsequent RPC may consume a late reply after timeout or cancellation.
        if not self.usable:
            raise ConnectionError("La etapa local ya no está disponible.")
        self.usable = False
        async with asyncio.timeout(timeout):
            data = pack(meta, arrays)
            self.proc.stdin.write(len(data).to_bytes(4, "big") + data)
            await self.proc.stdin.drain()
            size = int.from_bytes(await self.proc.stdout.readexactly(4), "big")
            require(8 <= size <= MAX_FRAME)
            self.bytes += 8 + size + len(data)
            result = unpack(await self.proc.stdout.readexactly(size))
            self.usable = True
            return result

    async def close(self):
        if not self.proc:
            return
        self.usable = False
        self.proc.stdin.close()
        # A partially read tensor may have paused the transport. Drain stdout
        # through EOF even after killing a stalled stage before releasing the lock.
        drain = asyncio.create_task(self.proc.communicate())
        try:
            await asyncio.wait_for(asyncio.shield(drain), 3)
        except (TimeoutError, asyncio.CancelledError) as exc:
            with suppress(ProcessLookupError):
                self.proc.kill()
            await drain
            if isinstance(exc, asyncio.CancelledError):
                raise


class Pipeline:
    def __init__(self, cuts, *, run=None, saved=None, hub=None, nodes=None,
                 replicas=Path("runs/pipeline-replica"), timeout=60):
        self.cuts = list(cuts)
        self.layout = profile(cuts)
        self.size = len(cuts) - 1
        self.run = run or secrets.token_hex(16)
        self.attempt = secrets.token_hex(16)
        self.saved = saved
        self.step = saved.plan["step"] if saved else 0
        self.hub, self.timeout, self.replicas = hub, timeout, replicas
        self.nodes = list(nodes) if nodes else [None] * self.size
        self.sessions = {}
        require(len(self.nodes) == self.size)
        self.local = [None if name else Process() for name in self.nodes]
        self.locks = [asyncio.Lock() for _ in self.nodes]
        self.stats = [dict(index=i, node=node or f"local-{i}", status="loading",
                           to=cuts[i + 1] - 1, peak_mib=None, mlx_mib=None,
                           compute_s=0., wait_s=0., **{"from": cuts[i]})
                      for i, node in enumerate(self.nodes)]
        self.remote_start = hub.transfer_bytes if hub else 0
        self.boundary_bytes = 0
        self.tokens = 0

    @property
    def transfer_bytes(self):
        remote = self.hub.transfer_bytes - self.remote_start if self.hub else 0
        return sum(p.bytes for p in self.local if p) + remote

    def sessions_current(self):
        return all(session and self.hub.session_id(node) == session
                   for node, session in self.sessions.items())

    async def __aenter__(self):
        # A resumed attempt may use replacements. Once opened, never address
        # an old RPC (even close) to a newly connected worker with the same name.
        self.sessions = {n: self.hub.session_id(n) for n in self.nodes if n}
        if not self.sessions_current():
            raise ConnectionError("Falta una sesión de etapa.")
        build = manifest.build
        if self.layout != MVP:
            from .large import build
            # No local emulation or collocating two full-size shards.
            peers = self.hub.nodes() if self.hub else {}
            ids = [peers.get(n, {}).get("machine") if n else machine_id() for n in self.nodes]
            require(self.nodes[1] is None and None not in ids and "0" * 32 not in ids
                    and len(set(ids)) == self.size)
        self.manifest = await asyncio.to_thread(build, self.cuts)
        self.base = checkpoint.fingerprint(self.manifest)
        if self.saved:
            require(self.run == self.saved.plan["run"] and self.base == self.saved.plan["base"])

        async def start(i):
            if self.local[i]:
                await self.local[i].start(self.replicas)
            await self.call(i, "init", self.saved.states[i] if self.saved else {},
                            cuts=self.cuts, base=self.base,
                            timeout=300 if self.layout != MVP else self.timeout)
            self.stats[i]["status"] = "ready"

        try:
            await together(start(i) for i in range(self.size))
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        async def end(i):
            if self.local[i]:
                await self.local[i].close()
            else:
                with suppress(Exception):
                    await self.call(i, "close", {}, timeout=3)
            self.stats[i]["status"] = "stopped"
        await together(end(i) for i in range(self.size))

    async def call(self, i, op, arrays, *, timeout=None, **kwargs):
        meta = dict(run=self.run, stage=i, attempt=self.attempt, step=self.step, op=op, **kwargs)
        async with self.locks[i]:
            start = time.perf_counter()
            timeout = timeout or self.timeout
            if self.local[i]:
                info, out = await self.local[i].call(meta, arrays, timeout)
            else:
                node = self.nodes[i]
                session = self.sessions.get(node)
                if not session or self.hub.session_id(node) != session:
                    raise ConnectionError("Cambió la sesión de la etapa.")
                info, out = await self.hub.call(node, meta, arrays, timeout)
                if self.hub.session_id(node) != session:
                    raise ConnectionError("Resultado de una sesión vencida.")
            elapsed = time.perf_counter() - start
            stats = self.stats[i]
            for field, key in (("peak_mib", "rss_mib"), ("mlx_mib", "mlx_mib")):
                require(type(info[key]) in (float, int) and info[key] >= 0)
                stats[field] = max(stats[field] or 0, info[key])
            if op in ("forward", "backward", "update"):
                require(0 <= info["compute_s"] <= elapsed + 1)
                stats["compute_s"] += info["compute_s"]
                stats["wait_s"] += max(0., elapsed - info["compute_s"])
            return info, out

    async def forward(self, inputs, micro=None):
        x, last, targets = inputs
        b, t = x.shape
        require(b <= self.layout.max_batch and t <= self.layout.max_tokens)
        for i in range(self.size):
            _, out = await self.call(i, "forward", dict(x=x, last=last, targets=targets),
                                     train=micro is not None, micro=micro)
            final = i == self.size - 1
            x = tensor(out["y"], np.float32, (b, 4) if final else (b, t, self.layout.hidden))
            if not final:
                self.boundary_bytes += x.nbytes
        return x

    async def _backward(self, micro, shape):
        arrays = {}
        for i in reversed(range(self.size)):
            info, result = await self.call(i, "backward", arrays, micro=micro)
            if i == self.size - 1:
                loss = info["loss"]
                require(type(loss) is float and np.isfinite(loss) and loss >= 0)
            if i:
                dx = tensor(result["dx"], np.float32, (*shape, self.layout.hidden))
                self.boundary_bytes += dx.nbytes
                arrays = {"dy": dx}
            else:
                require(not result)
        return loss

    async def train_step(self, rows, trace=False):
        """Flush all microbatches under the same version before the Adam barrier."""
        require(1 <= len(rows) <= 8)
        width = 2 if self.layout == MVP and len(rows) % 2 == 0 else 1
        micros = [batch(rows[j:j + width]) for j in range(0, len(rows), width)]
        logits = await together(self.forward(data, j) for j, data in enumerate(micros))
        losses = await together(self._backward(j, data[0].shape) for j, data in enumerate(micros))
        updates = await together(self.call(i, "update", {}, count=len(micros), trace=trace)
                                 for i in range(self.size))
        require(all(type(info.get("version")) is int and info["version"] == self.step + 1
                    for info, _ in updates))
        self.step += 1
        self.tokens += sum(int((last + 1).sum()) for _, last, _ in micros)
        result = {"logits": np.vstack(logits), "loss": np.array(losses, np.float32)}
        if trace:
            for name in ("grad", "adapter"):
                result[name] = np.concatenate([
                    tensor(values[name], np.float32, (self.layout.adapter_per_layer * (self.cuts[i + 1] - self.cuts[i]),))
                    for i, (_, values) in enumerate(updates)])
        return result

    async def commit(self, folder, history, **cursor):
        plan = dict(run=self.run, attempt=self.attempt, cuts=self.cuts, base=self.base,
                    step=self.step, **cursor)
        results = await together(self.call(i, "snapshot", {}, plan=plan) for i in range(self.size))
        parts = [out["data"].tobytes() for _, out in results]
        body = checkpoint.assemble(plan, self.manifest, history, parts)
        key = checkpoint.sha(body)
        saved = checkpoint.decode(body, key)
        # A real remote node is mandatory when the job spans multiple machines.
        replica = next((i for i, name in enumerate(self.nodes) if name), 0)
        ack, _ = await self.call(replica, "replica", {"data": np.frombuffer(body, np.uint8)}, key=key)
        require(ack["key"] == key)
        await asyncio.to_thread(checkpoint.save, folder, body, key)
        return saved
