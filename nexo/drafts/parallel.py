"""Two frozen Qwen3 prefixes over authenticated RPC, trainable suffix on the coordinator."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import sys
import time
import uuid
from contextlib import asynccontextmanager, nullcontext

import numpy as np

from . import finetune as ft
from .weights import REVISION, ROOT, WEIGHTS, digest, verify


def corpus(folder, source, *, share=None):
    """Bind remote consent to the exact manifest and both files it hashes."""
    data = folder / "data"
    manifest = data / "source.json"
    if (ft.RUNS.is_symlink() or ft.RUNS not in data.resolve().parents
            or data.is_symlink() or manifest.is_symlink()):
        raise ValueError
    raw = manifest.read_bytes()
    if share is not None:
        import hashlib
        if not secrets.compare_digest(hashlib.sha256(raw).hexdigest(), share):
            raise ValueError
    receipt = json.loads(raw)
    if receipt["source"] != source or receipt["revision"] != REVISION:
        raise ValueError
    for part in ("train", "valid"):
        path = data / (part + ".jsonl")
        if path.stat().st_size > 4_000_000 or digest(path) != receipt[part + "_sha256"]:
            raise ValueError
    return receipt


def prepare(desk, share):
    # Release the whole generator before materializing any training shard.
    desk.model = desk.active = None
    import gc
    import mlx.core as mx
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    receipt = corpus(desk.folder, desk.kb.sha, share=share)
    verify(desk.weights)
    from mlx_lm.tokenizer_utils import load
    tokenizer = load(desk.weights, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True},
                     eos_token_ids=json.loads((desk.weights / "config.json").read_text())["eos_token_id"])
    splits = []
    for part in ("train", "valid"):
        path = desk.folder / "data" / (part + ".jsonl")
        rows = ft._read_split(path, expected=receipt[part + "_sha256"])
        if len(rows) != receipt[part] or len(rows) > 128:
            raise ValueError
        splits.append(ft._encode(tokenizer, rows, path.name))
    if (sum(len(x) for rows in splits for x, _ in rows) > 65536
            or receipt != corpus(desk.folder, desk.kb.sha, share=share)):
        raise ValueError
    return receipt, splits[0], splits[1]


@asynccontextmanager
async def local_cluster(indices=(0, 1)):
    """Run the selected stages in fresh processes over an ephemeral loopback port."""
    import uvicorn
    from fastapi import FastAPI
    from nexo.pipeline.transport import Hub

    class Server(uvicorn.Server):
        def capture_signals(self):
            return nullcontext()

    token = secrets.token_urlsafe(32)
    hub = Hub(token)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/drafts/pipeline", hub.app)
    server = Server(uvicorn.Config(app, access_log=False, proxy_headers=False, log_level="warning"))
    workers = []
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        serve = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(30):
                while not server.started:
                    if serve.done():
                        raise ConnectionError
                    await asyncio.sleep(.05)
                env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG") if k in os.environ}
                env.update(NEXO_TOKEN=token, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
                for i in indices:
                    workers.append(await asyncio.create_subprocess_exec(
                        sys.executable, "-B", "-m", "nexo.drafts.worker", "--stage", str(i), "--url", url,
                        cwd=ROOT, env=env, stdin=asyncio.subprocess.DEVNULL, start_new_session=True))
                while not {f"draft-{i}" for i in indices} <= hub.nodes().keys():
                    if any(p.returncode is not None for p in workers):
                        raise ConnectionError
                    await asyncio.sleep(.1)
            yield hub
        finally:
            for p in workers:
                if p.returncode is None:
                    try:
                        p.terminate()
                    except ProcessLookupError:
                        pass
            for p in workers:
                try:
                    await asyncio.wait_for(p.wait(), timeout=5)
                except TimeoutError:
                    p.kill()
                    await p.wait()
            server.should_exit = True
            await serve


def physical(hub):
    from nexo.pipeline.transport import machine_id
    nodes = hub.nodes()
    ids = {machine_id(), *(nodes.get(f"draft-{i}", {}).get("machine") for i in (0, 1))}
    return len(ids) == 3 and None not in ids and "0" * 32 not in ids


def placement(hub):
    """Snapshot the placement before any await. IDs stay on the coordinator."""
    from nexo.pipeline.transport import machine_id
    local = machine_id()
    if not hub or local == "0" * 32:
        return {}
    nodes = hub.nodes()
    return {i: machine for i in (0, 1)
            if (machine := nodes.get(f"draft-{i}", {}).get("machine")) not in (None, local, "0" * 32)}


def remote_stages(hub):
    return list(placement(hub))


class Pair:
    """Pin one remote stage. The other prefix exits before loading the suffix."""
    def __init__(self, remote, local, index):
        self.hubs = {f"draft-{index}": remote, f"draft-{1-index}": local}

    def nodes(self):
        return {k: hub.nodes()[k] for k, hub in self.hubs.items()}

    @property
    def transfer_bytes(self):
        return sum(h.transfer_bytes for h in self.hubs.values())

    async def call(self, node, *args, **kwargs):
        return await self.hubs[node].call(node, *args, **kwargs)


@asynccontextmanager
async def pair_cluster(remote, expected):
    if placement(remote) != expected:
        raise ConnectionError
    index, = expected
    async with local_cluster((1 - index,)) as local:
        if placement(remote) != expected:
            raise ConnectionError
        yield Pair(remote, local, index)


async def prefixes(hub, rows, run, state, remote):
    """Overlap stage 0 of row n+1 with stage 1 of row n. Keep sequence order for SGD."""
    from nexo.pipeline.transport import identity
    attempt = uuid.uuid4().hex
    pids = {}
    peaks = [0, 0]
    start_bytes = hub.transfer_bytes
    machines = [hub.nodes()[f"draft-{i}"]["machine"] for i in (0, 1)]
    if remote and isinstance(hub, Pair):
        from nexo.pipeline.transport import machine_id
        if (len(remote_stages(hub)) != 1 or machines.count(machine_id()) != 1
                or state.get("mode") != "physical_pair"):
            raise ConnectionError
    elif remote and not physical(hub):
        raise ConnectionError

    device = asyncio.Lock()

    async def stage(index, x, step):
        node = f"draft-{index}"
        if hub.nodes()[node]["machine"] != machines[index]:
            raise ConnectionError
        meta = dict(run=run, attempt=attempt, stage=index, step=step, op="draft_forward", revision=REVISION)
        identity(meta)
        # One shared GPU in the local demo. Different Macs can run concurrently.
        async with (nullcontext() if remote else device):
            info, arrays = await hub.call(node, meta, {"x": x}, timeout=90)
        y = arrays["x"]
        if (info["revision"] != REVISION or info["stage"] != index or set(arrays) != {"x"}
                or type(info["pid"]) is not int or info["pid"] <= 0
                or type(info["peak_bytes"]) is not int or info["peak_bytes"] < 0
                or pids.setdefault(index, info["pid"]) != info["pid"]
                or y.dtype != np.float32 or y.shape != (1, x.shape[1], 2560) or not np.isfinite(y).all()):
            raise ValueError
        peaks[index] = max(peaks[index], info["peak_bytes"])
        return y

    queue = asyncio.Queue(maxsize=1)
    features = []

    async def first():
        for i, (tokens, _) in enumerate(rows):
            await queue.put(await stage(0, np.asarray([tokens], dtype=np.int32), i))
            state["prefix_0"] = i + 1

    async def second():
        for i, (_, targets) in enumerate(rows):
            features.append((await stage(1, await queue.get(), i), targets))
            state["prefix_1"] = i + 1

    async with asyncio.TaskGroup() as group:
        group.create_task(first())
        group.create_task(second())
    if not remote and len({pids[0], pids[1], os.getpid()}) != 3:
        raise ValueError
    state.update(prefix_peak_bytes=peaks, transfer_bytes=hub.transfer_bytes - start_bytes)
    return features


def suffix(folder, run, train, valid, steps, receipt, state):
    from .shard import load_tail
    model = load_tail(WEIGHTS)
    destination = folder / ("split-" + run)
    receipt["execution"] = {key: state[key] for key in ("mode", "transfer_bytes", "prefix_peak_bytes")}
    metrics = ft.fit(model, train, valid, steps, destination, receipt, report=lambda step: state.update(step=step))
    # The previous adapter remains selectable after any incomplete attempt.
    pointer = folder / (".split-" + run)
    with pointer.open("x") as f:
        f.write(run)
    pointer.replace(folder / "active-split")
    return metrics


class Trainer:
    def __init__(self, pool, *, hub=None, share=None):
        self.pool, self.hub, self.share = pool, hub, share
        self.state = {"status": "idle"}
        self.task = None

    async def train(self, get_desk, lock, *, remote, steps, pair=False, expected=None):
        started = time.monotonic()
        mode = "physical_pair" if pair else "physical_macs" if remote else "local_processes"
        loop = asyncio.get_running_loop()
        state = self.state
        run = uuid.uuid4().hex
        try:
            if remote and (not expected or placement(self.hub) != expected):
                raise ConnectionError
            if pair and (not remote or len(expected) != 1):
                raise ValueError
            if remote and (not self.share or self.hub is None or (not pair and not physical(self.hub))):
                raise ValueError
            desk = await loop.run_in_executor(self.pool, get_desk)
            receipt, train, valid = await loop.run_in_executor(
                self.pool, prepare, desk, self.share if remote else None)
            state.update(status="prefix", mode=mode, total=len(train) + len(valid))
            if remote and placement(self.hub) != expected:
                raise ConnectionError
            if pair:
                cluster = pair_cluster(self.hub, expected)
            else:
                cluster = nullcontext(self.hub) if remote else local_cluster()
            async with cluster as hub:
                rows = await prefixes(hub, train + valid, run, state, remote)
            state.update(status="training")
            metrics = await loop.run_in_executor(self.pool, suffix, desk.folder, run,
                                                 rows[:len(train)], rows[len(train):], steps, receipt, state)
            state.update(status="completed", metrics=metrics, elapsed_ms=round((time.monotonic()-started)*1000))
        except Exception as error:
            state.update(status="failed", error=type(error).__name__)
        finally:
            lock.release()
