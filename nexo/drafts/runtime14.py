"""Local memory policy for a running three-machine demonstration on macOS."""
from __future__ import annotations

import time
from . import lowmem14, stream14, train14


def choose(memory, compact, *, wait=240):
    """Require three successive healthy samples after both remote prefixes."""
    deadline = time.monotonic() + wait
    samples = []
    while True:
        try:
            free, swaps = stream14._memory()
            if samples and samples[-1][1] != swaps:
                samples.clear()
            samples.append((free, swaps))
            samples = samples[-3:]
            if len(samples) == 3:
                minimum = min(s[0] for s in samples)
                if minimum >= memory["resident_bytes"] + memory["reserve_bytes"] + (256 << 20):
                    return False
                if compact and minimum >= compact["resident_bytes"] + compact["reserve_bytes"] + (128 << 20):
                    return True
        except MemoryError:
            samples.clear()
        if time.monotonic() >= deadline:
            raise MemoryError("Memoria insuficiente para ejecutar la etapa C.")
        time.sleep(2)


def tune(train, valid, steps, output, budget_bytes, report=None, *, block_layers=4):
    memory = train14.limits(budget_bytes, block_layers=block_layers)
    compact = lowmem14.limits(budget_bytes, block_layers=1)
    method = train14.tune
    reduced = choose(memory, compact)
    if reduced:
        method = lowmem14.tune
        memory = compact
    free, _ = stream14._memory()
    if reduced:
        pair = lowmem14.limits(budget_bytes, block_layers=2)
        if free >= pair["resident_bytes"] + pair["reserve_bytes"] + (128 << 20):
            memory = pair
    if free < memory["resident_bytes"] + memory["reserve_bytes"]:
        raise MemoryError("La memoria disponible cambió antes del ajuste.")
    # Keep room for the OS and temporary file-backed pages even when the
    # original MLX budget was set before the peers finished downloading.
    budget = min(memory["budget_bytes"], free)
    return method(train, valid, steps, output, budget, report=report, block_layers=memory["block_layers"])
