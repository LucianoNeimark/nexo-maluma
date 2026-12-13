"""Compare Qwen3's two frozen prefixes over local HTTP, without training the tail."""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from nexo.drafts import parallel
from nexo.drafts.shard import CUTS, MAX_TOKENS, WIDTH
from nexo.drafts.weights import MODEL, REVISION

SEED = 2026


@contextmanager
def wire(mode):
    original = os.environ.get("NEXO_SPLIT_WIRE")
    try:
        os.environ["NEXO_SPLIT_WIRE"] = mode
        yield
    finally:
        if original is None:
            os.environ.pop("NEXO_SPLIT_WIRE", None)
        else:
            os.environ["NEXO_SPLIT_WIRE"] = original


class Trace:
    """Retain references to both RPC outputs. Hash only after the timed interval."""

    def __init__(self, hub):
        self.hub = hub
        self.rows = [[], []]

    def nodes(self):
        return self.hub.nodes()

    @property
    def transfer_bytes(self):
        return self.hub.transfer_bytes

    async def call(self, node, meta, arrays, timeout):
        info, out = await self.hub.call(node, meta, arrays, timeout)
        stage = self.rows[meta["stage"]]
        if meta["step"] != len(stage):
            raise ValueError("Respuesta fuera de orden.")
        stage.append(out["x"])
        return info, out

    def hashes(self, count, length):
        digests = []
        for stage in self.rows:
            if len(stage) != count:
                raise ValueError("Etapa incompleta.")
            digest = hashlib.sha256()
            for x in stage:
                if x.shape != (1, length, WIDTH) or x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError("Activaciones inválidas.")
                digest.update(np.ascontiguousarray(x, dtype="<f4"))
            digests.append(digest.hexdigest())
        return digests


async def measure(mode, rows, length):
    started = time.perf_counter()
    async with asyncio.timeout(120), parallel.local_cluster() as hub:
        if hub.fast != (mode == "auto"):
            raise RuntimeError("El coordinador no aplicó el transporte solicitado.")
        warmup = Trace(hub)
        await parallel.prefixes(warmup, rows[:1], uuid.uuid4().hex, {}, remote=False)
        warm_hashes = warmup.hashes(1, length)
        setup_s = time.perf_counter() - started
        trace, state = Trace(hub), {}
        start = time.perf_counter()
        features = await parallel.prefixes(trace, rows, uuid.uuid4().hex, state, remote=False)
        seconds = time.perf_counter() - start
        if len(features) != len(rows) or [i for _, i in features] != list(range(len(rows))):
            raise ValueError("Salidas de prefijos incompletas o fuera de orden.")
        hashes = trace.hashes(len(rows), length)
    return dict(wire=mode, setup_and_warmup_s=setup_s, seconds=seconds,
                tokens_s=len(rows) * length / seconds, transfer_bytes=state["transfer_bytes"],
                prefix_peak_bytes=state["prefix_peak_bytes"], activations_sha256=hashes,
                warmup_sha256=warm_hashes, finite=True)


async def benchmark(count, length):
    ids = np.random.default_rng(SEED).integers(0, 151643, size=(count, length), dtype=np.int32)
    rows = [(tokens.tolist(), i) for i, tokens in enumerate(ids)]
    results = []
    for mode in ("legacy", "auto"):
        with wire(mode):
            results.append(await measure(mode, rows, length))
    baseline, auto = results
    if any(baseline[k] != auto[k] for k in ("activations_sha256", "warmup_sha256")):
        raise ValueError("Divergencia de activaciones entre transportes.")
    return dict(mode="local_processes", operation="frozen_prefix_forward", model=MODEL,
                revision=REVISION, stages=[{"index": i, "from": CUTS[i], "to": CUTS[i+1] - 1}
                                           for i in (0, 1)],
                seed=SEED, synthetic=True, rows=count, tokens_per_row=length,
                input_sha256=hashlib.sha256(ids).hexdigest(), warmup_rows=1,
                transfer_scope="RPC bodies on loopback during measured rows",
                peak_scope="MLX process peak including setup and warmup, in stage order",
                results=results, parity_passed=True, speedup=baseline["seconds"] / auto["seconds"],
                traffic_reduction=1 - auto["transfer_bytes"] / baseline["transfer_bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=28)
    parser.add_argument("--tokens", type=int, default=310)
    parser.add_argument("--output", type=Path, required=True, help="Archivo JSON nuevo")
    args = parser.parse_args()
    if not (1 <= args.rows <= 128 and 1 <= args.tokens <= MAX_TOKENS and args.rows * args.tokens <= 65536):
        parser.error("La carga excede el contrato de los prefijos de borradores.")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Elegí una ruta nueva.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Local workers inherit stdout. Their progress messages stay out of the report.
    result = asyncio.run(benchmark(args.rows, args.tokens))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Medición guardada en {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
