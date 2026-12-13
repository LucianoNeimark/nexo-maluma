"""Elastic Qwen 0.5B training. Only a verified global barrier earns participation."""
import asyncio
import json
import secrets
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np

from nexo.pipeline import checkpoint, tasks
from nexo.pipeline.engine import evaluate, mode
from nexo.pipeline.manifest import SEED
from nexo.pipeline.profile import MAX_STAGES
from nexo.pipeline.session import Pipeline
from . import swarm_dynamic, swarm_plan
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


def _assignment(choice):
    plan, transport = choice
    return plan.stages, plan.cuts, transport


def _summary(choice, span):
    plan, transport = choice
    return dict(stages=list(plan.stages), cuts=list(plan.cuts), transport=transport,
                estimate_ms=round(plan.ms / span, 2))


async def _choose(hub, rank, required, deadline, expected, event):
    last = None
    next_check = monotonic() + 30
    while monotonic() < deadline:
        # A route that was too slow at admission may recover without a reconnect.
        if last and monotonic() >= next_check:
            await hub.refresh()
            next_check = monotonic() + 30
            if monotonic() >= deadline:
                break
        peers = hub.available()
        if last != peers:
            if len(peers) >= required:
                groups = await asyncio.to_thread(rank, peers)
                if peers != hub.available():
                    continue
                if groups:
                    nodes = [None if name == "B" else name for name in groups[0][0].stages]
                    live = hub.nodes()
                    if any(n and n not in live for n in nodes):
                        await asyncio.sleep(.1)
                        continue
                    if mode(nodes, live) != expected:
                        raise RuntimeError("Unverified swarm placement")
                    return groups, nodes, peers
            last = peers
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
                demo=False, progress=print, on_commit=None, observe=None,
                policy="dynamic", min_stages=2, max_stages=MAX_STAGES, rehearse_all=False) -> dict:
    """Use a fresh session folder. On peer loss, replay only the uncommitted step."""
    if (any(type(v) is not int or not 1 <= v <= 20 for v in (steps, quantum))
            or type(min_peers) is not int or not 1 <= min_peers <= 8
            or policy not in ("rotate", "dynamic")
            or type(min_stages) is not int or type(max_stages) is not int
            or not 2 <= min_stages <= max_stages <= MAX_STAGES
            or (policy == "rotate" and (min_stages, max_stages) != (2, MAX_STAGES))
            or (rehearse_all and (not demo or policy != "dynamic"))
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
    report = dict(mode=expected, policy=policy, reuses=0, loads=0, steps=0, target_steps=steps, stages=[], cuts=[],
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
    deadline = monotonic() + wait
    pipe = active = None
    required = max(min_peers, min_stages - 1)

    def rank(peers):
        if policy == "rotate":
            choice = swarm_plan.select(local, peers, counts, span, offset=len(losses))
            return [choice] if choice else []
        minimum = len(peers) + 1 if rehearse_all else min_stages
        return swarm_dynamic.cluster(local, peers, span, min_stages=minimum, max_stages=max_stages,
                                     previous=active, offset=len(losses))

    # Keep a single loaded pipeline across planning windows. A session change,
    # a new layout or any failed barrier invalidates the whole warm attempt.
    async with AsyncExitStack() as running:
        while len(losses) < steps:
            span = min(quantum, steps - len(losses))
            if policy == "dynamic" and pipe:
                await hub.refresh()
            groups, nodes, peers = await _choose(
                hub, rank, required, deadline, expected, event)
            required = min_stages - 1  # Initial quorum is for admission only.
            assignment = _assignment(groups[0])
            _, _, transport = assignment
            details = [_summary(choice, span) for choice in groups]
            cuts, stages = details[0]["cuts"], details[0]["stages"]
            links = {name: {key: round(value, 3) for key, value in metrics.items()
                            if key in ("rtt_ms", "p95_ms", "up_mbps", "down_mbps")}
                     for name, (_, metrics) in peers.items()}
            warm = pipe is not None and active == assignment and pipe.sessions_current()
            event("plan", **details[0], clusters=details, links=links, reused=warm)
            try:
                if not warm:
                    await running.aclose()
                    pipe = active = None
                    initial = saved
                    if saved and saved.plan["cuts"] != cuts:
                        initial = await asyncio.to_thread(repartition, saved, cuts)
                        event("repartition", previous=saved.plan["cuts"], cuts=cuts)
                    pipeline = BundledPipeline if transport == "bundled" else Pipeline
                    pipe = await running.enter_async_context(pipeline(
                        cuts, run=run, nodes=nodes, hub=hub, saved=initial,
                        replicas=folder / "pipeline-replica"))
                    active = assignment
                    report["loads"] += 1
                else:
                    report["reuses"] += 1

                for _ in range(span):
                    t0, sent = monotonic(), hub.transfer_bytes
                    saved = await _step(pipe, task, order, before, after, checkpoints)
                    elapsed = (monotonic() - t0) * 1000
                    losses.append(saved.plan["loss"])
                    for n in nodes:
                        if n:
                            counts[n] = counts.get(n, 0) + 1
                    report.update(steps=len(losses), cuts=cuts, stages=stages,
                                  transport=transport, checkpoint=saved.key, verified=True,
                                  state_sha256=state_digest(saved),
                                  eval=saved.history[-1] if saved.history else None)
                    event("commit", checkpoint=saved.key[:12], loss=losses[-1],
                          step_ms=round(elapsed, 2), wire_bytes=hub.transfer_bytes-sent)
                    if on_commit:
                        await on_commit(len(losses))
                    deadline = monotonic() + wait
                    current = hub.available()
                    if len(losses) < steps and not pipe.sessions_current():
                        raise ConnectionError("A participating session changed")
                    if current.keys() != peers.keys():
                        break
            except ConnectionError:
                # Lost acknowledgements never advance the saved optimizer state.
                await running.aclose()
                pipe = active = None
                event("recovery", from_checkpoint=saved.key[:12] if saved else None)
                await asyncio.sleep(.1)

    report["adapter_sha256"] = await asyncio.to_thread(
        export_adapter, saved, folder / "adapter.safetensors")
    event("complete")
    return report
