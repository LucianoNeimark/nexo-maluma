"""Run a measured Qwen 0.5B layout against the built-in task, one epoch at most."""
import asyncio
import time
from pathlib import Path

import numpy as np

from nexo.pipeline import checkpoint, tasks
from nexo.pipeline.engine import evaluate, mode
from nexo.pipeline.manifest import SEED
from nexo.pipeline.profile import MVP, profile
from nexo.pipeline.session import Pipeline
from nexo.product.wan import Estimate
from nexo.product.wan_pipeline import BundledPipeline


def _parity(actual, reference, losses, reference_losses):
    """Concatenation preserves layer order even when stage sizes differ."""
    errors = {"loss": float(np.max(np.abs(np.subtract(losses, reference_losses))))}
    for key in ("b", "m", "v"):
        a, b = (np.concatenate([part[key] for part in saved.states])
                for saved in (actual, reference))
        errors[key] = float(np.max(np.abs(a.astype(np.float64) - b)))
    return dict(exact=not any(errors.values()), max_abs=errors, elements=int(a.size))


async def _run(stages, cuts, hub, runs, task, steps, progress, *, bundled=False):
    nodes = [None if n == "B" else n for n in stages]
    detected = mode(nodes, hub.nodes() if hub else {})
    if detected is None:
        raise RuntimeError("Missing worker or ambiguous physical placement")
    folder = runs / "pipeline" / "checkpoints"
    rng = np.random.default_rng(SEED)
    before = rng.bit_generator.state
    rows = task.train
    order = rng.permutation(len(rows))
    history, losses = [], []
    train_s = commit_s = eval_s = 0.
    started = time.perf_counter()
    pipeline = BundledPipeline if bundled else Pipeline
    async with pipeline(cuts, nodes=nodes, hub=hub, replicas=runs / "pipeline-replica") as pipe:
        load_s = time.perf_counter() - started
        initial = pipe.transfer_bytes
        http = hub.transfer_bytes if hub else 0
        for step in range(1, steps + 1):
            cursor = step * 8
            batch = [rows[i] for i in order[cursor-8:cursor]]
            t = time.perf_counter()
            result = await pipe.train_step(batch)
            train_s += time.perf_counter() - t
            loss = float(result["loss"].mean())
            losses.append(loss)

            # Match Engine._epochs so the regular pipeline can resume a partial run.
            end = cursor == len(rows)
            if end:
                t = time.perf_counter()
                entry = await evaluate(pipe, task.eval)
                eval_s = time.perf_counter() - t
                history.append(dict(entry, round=1, step=step, train_loss=loss))
            t = time.perf_counter()
            saved = await pipe.commit(
                folder, history, round=int(end), rounds=1, task_id=task.task_id,
                digest=task.digest, rows=len(rows), loss=loss, cursor=0 if end else cursor,
                rng=rng.bit_generator.state if end else before)
            commit_s += time.perf_counter() - t
            if progress:
                progress(f"{runs.name} {step}/{steps} · loss {loss:.5f} · checkpoint {saved.key[:12]}")
        remote = hub.transfer_bytes - http if hub else 0
        ipc = pipe.transfer_bytes - initial - remote
        stats = [dict(s, node=name) for s, name in zip(pipe.stats, stages)]

    verified = await asyncio.to_thread(checkpoint.load, folder, saved.key)
    calls = getattr(hub, "training_calls", {}).get(pipe.run, {})
    result = dict(mode=detected, stages=list(stages), cuts=cuts, steps=steps,
                  transport="bundled" if bundled else "standard", calls=calls,
                  remote_calls=sum(sum(ops.values()) for ops in calls.values()),
                  task_sha256=task.digest, seed=SEED, losses=losses, stage_stats=stats,
                  wall_s=time.perf_counter() - started, train_s=train_s, commit_s=commit_s,
                  eval_s=eval_s, load_s=load_s, compute_s=sum(s["compute_s"] for s in stats),
                  tokens=pipe.tokens, tokens_s=pipe.tokens / (train_s + commit_s),
                  remote_bytes=remote, ipc_bytes=ipc, boundary_bytes=pipe.boundary_bytes,
                  checkpoint=verified.key, verified=True, resumable=verified.summary()["resumable"],
                  eval=history[0] if history else None)
    return result, verified


async def fit(plan: Estimate, hub, root: Path, steps: int, *, baseline: bool = False,
              progress=None, bundled=False, benchmark=False) -> dict:
    """Use a dedicated hub. HTTP bodies, IPC and stage compute include eval, not setup.

    Throughput covers training and commit. Wall time includes loading and verification.
    Parity compares the final LoRA and Adam tensors and every step's mean loss.
    """
    if type(steps) is not int or not 1 <= steps <= 20:
        raise ValueError("Choose 1 to 20 steps")
    names, cuts = plan.stages, list(plan.cuts)
    if (not names or len(names) != len(cuts) - 1 or len(set(names)) != len(names)
            or plan.coordinator != "B" or not set(names) <= {"A", "B", "C"}
            or profile(cuts) != MVP):
        raise ValueError("Expected a Qwen 0.5B plan coordinated by B")
    if (benchmark or bundled) and len(names) == 1:
        raise ValueError("A network comparison needs remote stages")
    task = tasks.load(root, None)
    if len(task.train) != 160:
        raise ValueError("Expected 160 built-in training examples")
    planned, reference = root / "planned", root / "baseline"
    planned.mkdir(parents=True, exist_ok=False)
    if baseline:
        reference.mkdir(exist_ok=False)
    transport = "bundled" if bundled else "standard"
    if benchmark:
        alternate = root / "alternate"
        alternate.mkdir(exist_ok=False)
        if progress:
            progress("First run · " + ("standard" if bundled else "bundled"))
        other, previous = await _run(names, cuts, hub, alternate, task, steps, progress,
                                     bundled=not bundled)
    if benchmark and progress:
        progress(f"Planned run · {transport}")
    report, saved = await _run(names, cuts, hub if len(names) > 1 else None,
                               planned, task, steps, progress, bundled=bundled)
    report.update(baseline=None, parity=None, benchmark=None)
    if benchmark:
        standard, grouped = (other, report) if bundled else (report, other)
        old = standard["train_s"] + standard["commit_s"]
        new = grouped["train_s"] + grouped["commit_s"]
        report["benchmark"] = dict(
            first=other["transport"], alternate=other, standard_s=old, bundled_s=new,
            speedup=old / new, standard_calls=standard["remote_calls"],
            bundled_calls=grouped["remote_calls"],
            parity=_parity(saved, previous, report["losses"], other["losses"]))

    if baseline:
        ref, single = await _run(["B"], [0, 24], None, reference, task, steps, progress)
        report.update(baseline=ref, parity=_parity(saved, single, report["losses"], ref["losses"]))
    return report
