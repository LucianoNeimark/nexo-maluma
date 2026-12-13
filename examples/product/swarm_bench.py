"""Local RTT experiment. Run python -m examples.product.swarm_bench --workers 1 3 --rtt-ms 0 37.

Uses one Mac, synthetic examples and loopback workers. No bandwidth cap or
packet loss. Elapsed training includes placement, load and commits, excluding
worker startup, calibration and teardown. BENCH lines are JSON observations.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import socket
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi import FastAPI
import uvicorn

from examples.product.lab import calibration
from examples.product.swarm import Rehearsal
from nexo.pipeline import tasks
from nexo.product.swarm_hub import SwarmHub
from nexo.product.swarm_state import state_digest
from nexo.product.swarm_train import train
from nexo.product.wan_fit import _run
from nexo.weights import ready


class DelayedHub(SwarmHub):
    def __init__(self, token, rtt_ms):
        super().__init__(token, demo=True)
        self.delay = rtt_ms / 2000

    async def _route(self, meta, arrays):
        # Delay each HTTP leg, not the training call. Fast results double as
        # the next poll (one RTT). Probes still pay the separate ACK + poll.
        if self.delay:
            await asyncio.sleep(self.delay)
        response = await super()._route(meta, arrays)
        if self.delay:
            await asyncio.sleep(self.delay)
        return response


def _summary(report, workers, rtt_ms, reference):
    events = report["events"]
    plans = [e for e in events if e["event"] == "plan"]
    timings = [e["step_ms"] for e in events if e["event"] == "commit"]
    losses, digest = reference
    if (not report["verified"] or report["mode"] != "local_processes"
            or len(timings) != report["steps"] or report["steps"] != len(losses)
            or not plans or any(len(e["stages"]) != workers + 1 for e in plans)):
        raise RuntimeError("Incomplete or unexpected benchmark placement")
    return dict(workers=workers, added_rtt_ms=rtt_ms, step_ms=timings, steps=report["steps"],
                cuts=report["cuts"], transport=report["transport"], reuses=report["reuses"],
                state_sha256=report["state_sha256"], losses=report["losses"],
                state_exact=report["state_sha256"] == digest, losses_exact=report["losses"] == losses)


async def trial(folder, local, workers, rtt_ms, args, reference):
    token = secrets.token_hex(24)
    hub = DelayedHub(token, rtt_ms)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/pipeline", hub.app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        rehearsal = Rehearsal(sock.getsockname()[1], token, local, folder)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error",
                                proxy_headers=False, timeout_graceful_shutdown=4))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(90):
                while not server.started:
                    if serving.done():
                        raise RuntimeError("Loopback listener failed")
                    await asyncio.sleep(.02)
                for _ in range(workers):
                    await rehearsal.add()
                while len(hub.available()) < workers:
                    if serving.done() or any(p.returncode is not None for p in rehearsal.children.values()):
                        raise RuntimeError("Loopback worker failed to join")
                    await asyncio.sleep(.05)
            hub.freeze()
            metrics = [m for _, m in hub.available().values()]
            start = perf_counter()
            report = await train(hub, local, folder, policy="dynamic", min_stages=workers+1,
                                 max_stages=workers+1, steps=args.steps, quantum=args.quantum,
                                 min_peers=workers, demo=True, progress=None)
            elapsed = perf_counter() - start
            return dict(_summary(report, workers, rtt_ms, reference), elapsed_s=round(elapsed, 4),
                        median_rtt_ms=round(median(m["rtt_ms"] for m in metrics), 3),
                        fast=all(m.get("fast") is True for m in metrics))
        finally:
            try:
                await hub.finish()
            finally:
                server.should_exit = True
                try:
                    await serving
                finally:
                    await rehearsal.close()


async def benchmark(args):
    if not ready():
        raise RuntimeError("Prepare the pinned Qwen 0.5B weights with ./nexo.sh setup first")
    local = calibration("B", 24)
    with TemporaryDirectory(prefix="nexo-bench-") as temp:
        root = Path(temp)
        ref, saved = await _run(["B"], [0, 24], None, root / "reference",
                                tasks.load(root, None), args.steps, None)
        reference = ref["losses"], state_digest(saved)
        print("BENCH", json.dumps(dict(workers=0, losses=reference[0], state_sha256=reference[1],
                                       task_sha256=ref["task_sha256"], seed=ref["seed"])), flush=True)
        for workers in args.workers:
            for rtt_ms in args.rtt_ms:
                folder = root / secrets.token_hex(8)
                folder.mkdir()
                row = await trial(folder, local, workers, rtt_ms, args, reference)
                print("BENCH", json.dumps(row, allow_nan=False), flush=True)
                if not (row["losses_exact"] and row["state_exact"]):
                    raise RuntimeError("Training diverged from the single-stage reference")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs="+", type=int, choices=range(1, 9), default=[1, 3])
    parser.add_argument("--rtt-ms", nargs="+", type=int, choices=range(501), metavar="0..500", default=[0, 37, 176])
    for option in ("--steps", "--quantum"):
        parser.add_argument(option, type=int, choices=range(1, 21), default=2)
    return parser.parse_args(argv)


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    asyncio.run(benchmark(arguments()))
