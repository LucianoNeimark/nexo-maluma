"""Compare all four traces at every barrier on the same offline MVP examples."""
import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from nexo.pipeline import tasks
from nexo.pipeline.engine import mode
from nexo.pipeline.manifest import SEED
from scripts.split_benchmark import listener
from nexo.pipeline.session import Pipeline

# FP16 boundary values round-trip exactly through FP32. Permit a few FP32
# roundoff units in the head, accumulation and optimizer, no FP16-scale drift.
EPS = float(np.finfo(np.float32).eps)
RTOL = 8 * EPS
ATOL = {"logits": 8 * EPS, "loss": 8 * EPS, "grad": EPS, "adapter": EPS / 128}
CUTS = ([0, 12, 24], [0, 8, 16, 24])


def compare(reference, candidate):
    if set(reference) != set(candidate) or set(candidate) != set(ATOL):
        raise ValueError("Traza incompleta")
    report = {}
    for name, atol in ATOL.items():
        a, b = reference[name], candidate[name]
        if (a.dtype != np.float32 or b.dtype != np.float32 or not a.size or a.shape != b.shape
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError(f"Traza inválida de {name}")
        magnitude = np.abs(a.astype(np.float64))
        delta = np.abs(a.astype(np.float64) - b)
        report[name] = {"max_abs": float(delta.max()),
                        "max_rel": float((delta / np.maximum(magnitude, EPS)).max())}
        if np.any(delta > atol + RTOL * magnitude):
            raise ValueError(f"Divergencia en {name}, {report[name]}")
    return report


def check_first_stage(trace, end):
    first = slice(0, end * 8192)
    # All B matrices start at zero. Check that a nonzero gradient reached
    # the first partition and that the optimizer actually applied an update.
    if not np.any(trace["grad"][first]) or not np.any(trace["adapter"][first]):
        raise ValueError("La primera etapa no se actualizó")


async def run(steps, hub=None):
    if not 1 <= steps <= 100:
        raise ValueError("Usá entre 1 y 100 pasos por ensayo de paridad")
    task = tasks.load(Path("runs"), None)
    start = time.perf_counter()

    def batch(i):
        return [task.train[j % len(task.train)] for j in range(4 * i, 4 * i + 4)]

    # Close each configuration before opening the next. At 100 steps the
    # reference traces need 150 MiB, with no weights or examples written to disk.
    async with Pipeline([0, 24]) as mono:
        reference = [await mono.train_step(batch(i), trace=True) for i in range(steps)]
    results = []
    where = "local_processes"
    for cuts in CUTS:
        overall = {k: {"max_abs": 0., "max_rel": 0.} for k in ATOL}
        options = {}
        if hub:
            nodes = ["A", None] if len(cuts) == 3 else ["A", None, "C"]
            where = mode(nodes, hub.nodes())
            if where is None:
                raise RuntimeError("Distribución de equipos sin verificar.")
            options = dict(nodes=nodes, hub=hub)
        async with Pipeline(cuts, **options) as split:
            for i, expected in enumerate(reference):
                actual = await split.train_step(batch(i), trace=True)
                try:
                    errors = compare(expected, actual)
                    if i == 0:
                        check_first_stage(actual, cuts[1])
                        first = errors
                except ValueError as exc:
                    raise ValueError(f"{len(cuts)-1} etapas, paso {i+1}, {exc}") from exc
                for name, metrics in errors.items():
                    for key, value in metrics.items():
                        overall[name][key] = max(value, overall[name][key])
        results.append(dict(mode=where, cuts=cuts, first=first, overall=overall, first_stage_changed=True))
    return dict(mode=where, seed=SEED, task_sha256=task.digest, steps=steps,
                microbatches=2, microbatch_size=2, atol=ATOL, rtol=RTOL, relative_floor=EPS,
                comparisons=results, parity_passed=True, elapsed_s=time.perf_counter() - start)


async def main(args):
    async with listener(args.vpn_ip, args.port, 3) as hub:
        return await run(args.steps, hub)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--vpn-ip", help="IPv4 privada del coordinador, nodos A y C")
    parser.add_argument("--port", type=int, default=8766)
    print(json.dumps(asyncio.run(main(parser.parse_args())), indent=2, allow_nan=False))
