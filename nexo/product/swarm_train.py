"""Elastic Qwen 0.5B training. Only a verified global barrier earns participation."""
import asyncio
import json
import secrets
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np

from nexo.pipeline import checkpoint, tasks
from nexo.pipeline.engine import evaluate, mode
from nexo.pipeline.manifest import SEED
from nexo.pipeline.session import Pipeline
from . import swarm_plan
from .swarm_state import export_adapter, repartition, state_digest
from .wan_pipeline import BundledPipeline


def _publish(folder, report):
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=folder, delete=False) as stream:
        path = Path(stream.name)
        try:
            json.dump(report, stream, allow_nan=False, indent=2)
            stream.flush()
            path.replace(folder / "report.json")
        finally:
            path.unlink(missing_ok=True)


async def _choose(hub, local, counts, span, required, deadline, expected, event):
    previous = None
    while monotonic() < deadline:
        peers = dict(hub.available())
        roster = set(peers)
        if roster != previous:
            if len(peers) >= required:
                choice = await asyncio.to_thread(swarm_plan.select, local, peers, counts, span)
                if choice:
                    plan, transport = choice
                    nodes = [None if name == "B" else name for name in plan.stages]
                    live = hub.nodes()
                    if any(n and n not in live for n in nodes):
                        await asyncio.sleep(.1)
                        continue
                    if mode(nodes, live) != expected:
                        raise RuntimeError("Unverified swarm placement")
                    return plan, nodes, transport, roster
            previous = roster
            event("waiting", measured=len(peers), required=required)
        await asyncio.sleep(.2)
    raise TimeoutError("Timed out waiting for a measured group with enough capacity")


async def _step(pipe, task, order, before, after, folder):
    """Same permutation and resume cursor as Engine._epochs, including validation."""
    start = pipe.step * 8
    batch = [task.train[i] for i in order[start:start + 8]]
    output = await pipe.train_step(batch)
    loss = float(output["loss"].mean())
    cursor = start + len(batch)
    end = cursor == len(order)
    history = []
    if end:
        scores = await evaluate(pipe, task.eval)
        history.append(dict(scores, round=1, step=pipe.step, train_loss=loss))
    saved = await pipe.commit(
        folder, history, round=int(end), rounds=1, task_id=task.task_id,
        digest=task.digest, rows=len(order), loss=loss, cursor=0 if end else cursor,
        rng=after if end else before)
    return await asyncio.to_thread(checkpoint.load, folder, saved.key)


async def train(hub, local, folder: Path, *, steps=4, quantum=2, wait=90, min_peers=1,
                demo=False, progress=print, on_commit=None, observe=None) -> dict:
    """Use a fresh session folder. On peer loss, replay only the uncommitted step."""
    if (any(type(v) is not int or not 1 <= v <= 20 for v in (steps, quantum))
            or type(min_peers) is not int or not 1 <= min_peers <= 8
            or type(wait) not in (int, float) or not 0 < wait <= 3600):
        raise ValueError("Invalid swarm budget")
    folder = Path(folder)
    checkpoints = folder / "pipeline" / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=False)
    task = tasks.load(folder, None)
    if len(task.train) != 160:
        raise ValueError("Expected the built-in training task")
    rng = np.random.default_rng(SEED)
    before = rng.bit_generator.state
    order = rng.permutation(len(task.train))
    after = rng.bit_generator.state
    started = monotonic()
    expected = "local_processes" if demo else "physical_macs"
    counts, losses, events = {}, [], []
    report = dict(mode=expected, steps=0, target_steps=steps, stages=[], cuts=[],
                  checkpoint=None, state_sha256=None, adapter_sha256=None, contributions=counts,
                  losses=losses, events=events, verified=False, elapsed_s=0., eval=None)

    def event(kind, **fields):
        entry = dict(event=kind, step=len(losses), **fields)
        events.append(entry)
        report["elapsed_s"] = monotonic() - started
        _publish(folder, report)
        if observe:
            observe(report)
        if progress:
            progress(f"Swarm {kind} · {len(losses)}/{steps} · {json.dumps(fields)}")

    run = secrets.token_hex(16)
    saved = None
    required = min_peers
    deadline = monotonic() + wait
    while len(losses) < steps:
        span = min(quantum, steps - len(losses))
        plan, nodes, transport, roster = await _choose(
            hub, local, counts, span, required, deadline, expected, event)
        required = 1  # Initial quorum is only for admission.
        cuts, stages = list(plan.cuts), list(plan.stages)
        links = {name: {key: round(value, 3) for key, value in metrics.items()
                        if key in ("rtt_ms", "p95_ms", "up_mbps", "down_mbps")}
                 for name, (_, metrics) in hub.available().items() if name in stages}
        event("plan", cuts=cuts, stages=stages, transport=transport, links=links)
        initial = saved
        if saved and saved.plan["cuts"] != cuts:
            initial = await asyncio.to_thread(repartition, saved, cuts)
            event("repartition", previous=saved.plan["cuts"], cuts=cuts)
        pipeline = BundledPipeline if transport == "bundled" else Pipeline
        try:
            async with pipeline(cuts, run=run, nodes=nodes, hub=hub, saved=initial,
                                replicas=folder / "pipeline-replica") as pipe:
                for _ in range(span):
                    saved = await _step(pipe, task, order, before, after, checkpoints)
                    losses.append(saved.plan["loss"])
                    for n in nodes:
                        if n:
                            counts[n] = counts.get(n, 0) + 1
                    report.update(steps=len(losses), cuts=cuts, stages=stages,
                                  transport=transport, checkpoint=saved.key, verified=True,
                                  state_sha256=state_digest(saved),
                                  eval=saved.history[-1] if saved.history else None)
                    event("commit", checkpoint=saved.key[:12], loss=losses[-1])
                    if on_commit:
                        await on_commit(len(losses))
                    deadline = monotonic() + wait
                    current = set(hub.available())
                    if current != roster:
                        departed = sorted(n for n in nodes if n and n not in current)
                        if departed and len(losses) < steps:
                            event("recovery", from_checkpoint=saved.key[:12], departed=departed)
                        break
        except ConnectionError:
            # A tentative Adam update or a lost replica ACK never changes saved.
            event("recovery", from_checkpoint=saved.key[:12] if saved else None)
            await asyncio.sleep(.1)

    report["adapter_sha256"] = await asyncio.to_thread(
        export_adapter, saved, folder / "adapter.safetensors")
    event("complete")
    return report
