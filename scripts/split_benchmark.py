"""Identical training/eval work in 1, 2 and 3 processes, locally or over the VPN."""
import argparse
import asyncio
import getpass
import ipaddress
import itertools
import json
import os
import resource
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI

from nexo.pipeline import tasks
from nexo.pipeline.engine import mode
from nexo.pipeline.manifest import SEED
from nexo.pipeline.session import Pipeline, batch
from nexo.pipeline.transport import Hub
from nexo.worker import PRIVATE_NETWORKS


def rebalance(stats, manifest):
    """Minimize the worse of relative compute load and estimated peak residency.

    Keep the non-block component of RSS on its original device. This includes
    embeddings, output head and process overhead. Validate the estimate by rerun.
    """
    peaks = [max(s["peak_mib"], s["mlx_mib"]) for s in stats]
    counts = [s["to"] - s["from"] + 1 for s in stats]
    costs = [s["compute_s"] / n for s, n in zip(stats, counts)]
    block = sum(v["bytes"] for k, v in manifest["tensors"].items()
                if k.startswith("model.layers.0.")) / 2**20
    mean_time = sum(s["compute_s"] for s in stats) / len(stats)
    mean_mem = sum(peaks) / len(stats)

    def score(cuts):
        sizes = np.diff(cuts)
        seconds = max(n * c for n, c in zip(sizes, costs))
        mib = max(p + (n - old) * block for n, old, p in zip(sizes, counts, peaks))
        return max(seconds / mean_time, mib / mean_mem), seconds, mib

    candidates = ([0, *inner, 24] for inner in itertools.combinations(range(1, 24), len(stats) - 1))
    return min(candidates, key=score)


async def measure(task, cuts, steps, hub=None):
    nodes = {1: [None], 2: ["A", None], 3: ["A", None, "C"]}[len(cuts) - 1]
    if not hub:
        nodes = [None] * len(nodes)
    where = mode(nodes, hub.nodes() if hub else {})
    if hub and len(nodes) > 1 and where != "physical_macs":
        raise RuntimeError("No se pudieron verificar equipos distintos.")
    rng = np.random.default_rng(SEED)
    loading = time.perf_counter()
    async with Pipeline(cuts, nodes=nodes, hub=hub) as pipe:
        load_s = time.perf_counter() - loading
        start_bytes = pipe.transfer_bytes
        start = time.perf_counter()
        losses = []
        for step in range(steps):
            offset = (step * 8) % len(task.train)
            if not offset:
                order = rng.permutation(len(task.train))
            rows = [task.train[i] for i in order[offset:offset+8]]
            trace = await pipe.train_step(rows)
            losses.append(float(trace["loss"].mean()))
        elapsed = time.perf_counter() - start
        train_bytes = pipe.transfer_bytes - start_bytes
        boundaries = pipe.boundary_bytes
        stages = [s.copy() for s in pipe.stats]
        for s in stages:
            s["idle_s"] = max(0., elapsed - s["compute_s"])
        correct, latency, ce = 0, [], []
        for row in task.eval:
            t = time.perf_counter()
            inputs = batch([row])
            y = (await pipe.forward(inputs))[0]
            target = int(inputs[2][0])
            correct += int(y.argmax() == target)
            ce.append(float(np.logaddexp.reduce(y.astype(np.float64)) - y[target]))
            latency.append(1000 * (time.perf_counter() - t))
        for s, now in zip(stages, pipe.stats):
            for key in ("peak_mib", "mlx_mib"):
                s[key] = now[key]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        return dict(mode=where, cuts=cuts, steps=steps, task_sha256=task.digest, seed=SEED,
                    load_s=load_s, train_s=elapsed, train_tokens=pipe.tokens,
                    tokens_s=pipe.tokens / elapsed, transfer_bytes=train_bytes,
                    boundary_bytes=boundaries, train_loss=float(np.mean(losses)), stages=stages,
                    driver_peak_mib=rss, eval_loss=float(np.mean(ce)), correct=correct,
                    total=len(task.eval), accuracy=correct / len(task.eval),
                    p50_ms=float(np.percentile(latency, 50)), p95_ms=float(np.percentile(latency, 95)),
                    suggested_cuts=rebalance(stages, pipe.manifest))


@asynccontextmanager
async def listener(ip, port, stages):
    if not ip:
        yield None
        return
    if not any(ipaddress.IPv4Address(ip) in network for network in PRIVATE_NETWORKS):
        raise ValueError("Usá la dirección de la VPN privada.")
    if not 1 <= port <= 65535:
        raise ValueError("Puerto inválido.")
    token = os.environ.pop("NEXO_TOKEN", "") or getpass.getpass("Clave compartida: ")
    if not 24 <= len(token) <= 256 or not all(33 <= ord(c) < 127 for c in token):
        raise ValueError("Se requiere una clave efímera de 24 a 256 caracteres ASCII.")
    hub = Hub(token)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/pipeline", hub.app)
    server = uvicorn.Server(uvicorn.Config(app, host=ip, port=port, log_level="warning",
                                            proxy_headers=False, access_log=False))
    serving = asyncio.create_task(server.serve())
    try:
        required = {1: set(), 2: {"A"}, 3: {"A", "C"}}[stages]
        print("Esperando nodos de la VPN", sorted(required), file=sys.stderr, flush=True)
        async with asyncio.timeout(180):
            while not server.started or not required <= hub.nodes().keys():
                if serving.done() or server.should_exit:
                    raise RuntimeError("El listener se detuvo.")
                await asyncio.sleep(.2)
        yield hub
    finally:
        server.should_exit = True
        await serving


async def benchmark(args):
    task = tasks.load(Path("runs"), None)
    async with listener(args.vpn_ip, args.port, max(args.stages)) as hub:
        results = []
        for n in args.stages:
            cuts = list(range(0, 25, 24 // n))
            first = await measure(task, cuts, args.steps, hub)
            results.append(first)
            if args.rebalance and first["suggested_cuts"] != cuts:
                results.append(await measure(task, first["suggested_cuts"], args.steps, hub))
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--local", action="store_true")
    group.add_argument("--vpn-ip", help="IPv4 privada del coordinador, nodos A y C")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--stages", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--rebalance", action="store_true", help="Repetir con los cortes estimados")
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000 or not 1 <= args.port <= 65535:
        parser.error("Cantidad de pasos o puerto inválido.")
    print(json.dumps(asyncio.run(benchmark(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
