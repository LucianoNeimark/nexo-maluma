"""Isolated, offline timing probe for the Qwen 0.5B pipeline on Apple Silicon."""
import resource
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .wan import LAYERS


def _ram_mib():
    try:
        ram = int(subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL, timeout=5
        ))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("Could not read physical memory on this Mac") from exc
    if ram <= 0:
        raise ValueError("Invalid physical memory size")
    return ram / 2**20


def _peak_mib():
    from mlx import core as mx

    # Unified memory can be counted in both metrics. macOS reports RSS in bytes.
    return max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, mx.get_peak_memory()) / 2**20


def _stage_and_batch(cuts):
    from nexo.pipeline.manifest import SEED
    from nexo.pipeline.model import Stage
    from nexo.pipeline.session import batch
    from nexo.pipeline.tasks import load

    rows = load(Path("runs"), None).train
    first_pair = np.random.default_rng(SEED).permutation(len(rows))[:2]
    return Stage(cuts, 0), batch([rows[i] for i in first_pair])


def calibrate(name: str, max_layers: int = 24) -> dict:
    """Probe exactly the requested prefix in a fresh process. Never update weights.

    Both capacity bounds are capped at the measured depth, including embeddings.
    The RAM field describes physical memory, not a promise of free space.
    """
    if name not in ("A", "B", "C") or type(max_layers) is not int or not 1 <= max_layers <= LAYERS:
        raise ValueError("Expected node A, B or C and a layer limit from 1 to 24")
    ram = _ram_mib()
    cuts = [0, LAYERS] if max_layers == LAYERS else [0, max_layers, LAYERS]
    stage, inputs = _stage_and_batch(cuts)
    # Warm both directions. Only a complete model derives its loss from targets.
    output = stage.forward(*inputs)
    dy = None if stage.final else np.full_like(output, 2**-13, dtype=np.float32)
    stage.backward(*inputs, dy)
    forward, backward = [], []
    for _ in range(3):
        # Stage materializes the output and checks gradients on each call.
        start = perf_counter_ns()
        stage.forward(*inputs)
        middle = perf_counter_ns()
        stage.backward(*inputs, dy)
        end = perf_counter_ns()
        forward.append(middle - start)
        backward.append(end - middle)
    scale = max_layers * 1_000_000
    return dict(name=name, first_capacity=max_layers, capacity=max_layers,
                forward_ms=median(forward) / scale, backward_ms=median(backward) / scale,
                coordinator=name == "B", peak_mib=_peak_mib(), ram_mib=ram,
                protocol="nexo-wan-v1")
