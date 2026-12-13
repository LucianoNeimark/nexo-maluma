"""Offline placement estimates for the three supported Qwen 0.5B topologies.

All times are ms. Only the coordinator and a worker exchange tensors. A link
represents a measured, authorized worker -> coordinator session in both directions.
"""
from dataclasses import dataclass
from itertools import combinations, pairwise, permutations
from math import isfinite

from nexo.pipeline.profile import MVP

LAYERS = 24
_MICROS = 4
_SLOT_BYTES = MVP.hidden * 4
# Token slots after padding, not input text. Built-in task, seed 2026, epoch 1,
# pairs within batches of eight. See examples/product/WAN.md for regeneration.
SLOTS = (
    146, 150, 142, 152, 146, 148, 146, 150, 160, 156, 148, 152, 148, 150, 150, 148,
    142, 154, 150, 144, 148, 146, 144, 150, 142, 142, 146, 144, 152, 156, 146, 146,
    158, 146, 154, 148, 142, 148, 148, 146, 146, 150, 146, 150, 148, 146, 148, 144,
    142, 156, 148, 138, 154, 148, 152, 150, 148, 154, 148, 150, 144, 152, 150, 140,
    148, 136, 144, 146, 148, 152, 144, 150, 150, 144, 148, 144, 146, 150, 146, 144,
)
STATE_BYTES = MVP.adapter_per_layer * 3 * 4  # LoRA B and Adam m, v in FP32


def _positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


@dataclass(frozen=True)
class Node:
    name: str
    first_capacity: int  # layers with embeddings, after reserving head/OS/runtime memory
    capacity: int        # layers without embeddings
    forward_ms: float    # average per layer and two-example microbatch
    backward_ms: float   # includes recomputation
    coordinator: bool = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or type(self.coordinator) is not bool:
            raise ValueError("Expected a node name and boolean coordinator eligibility")
        if any(type(v) is not int or not 0 <= v <= LAYERS for v in (self.first_capacity, self.capacity)):
            raise ValueError("Expected measured layer capacities in [0, 24]")
        if not all(map(_positive, (self.forward_ms, self.backward_ms))):
            raise ValueError("Expected positive per-layer timings")


@dataclass(frozen=True)
class Link:
    worker: str
    coordinator: str
    rtt_ms: float
    up_mbps: float    # worker to coordinator
    down_mbps: float  # coordinator to worker
    fast: bool = False  # training results double as the next poll

    def __post_init__(self):
        if type(self.fast) is not bool:
            raise ValueError("Expected a boolean fast-handoff flag")
        if type(self.rtt_ms) not in (int, float) or not isfinite(self.rtt_ms) or self.rtt_ms < 0:
            raise ValueError("Expected a nonnegative RTT")
        if not all(map(_positive, (self.up_mbps, self.down_mbps))):
            raise ValueError("Expected positive bidirectional goodput")


@dataclass(frozen=True, order=True)
class Estimate:
    ms: float
    stages: tuple[str, ...]
    cuts: tuple[int, ...]
    boundary_bytes: int
    snapshot_bytes: int
    replica_bytes: int

    @property
    def coordinator(self):
        return self.stages[len(self.stages) // 2]


def _simulate(order, cuts, paths, steps, *, bundled=False, offset=0):
    """Start with warm polls and serialize RPCs per stage."""
    widths = [b - a for a, b in pairwise(cuts)]
    n = len(order)
    stages = range(n)
    forward_ms = [widths[i] * order[i].forward_ms for i in stages]
    backward_ms = [widths[i] * order[i].backward_ms for i in stages]
    ready = [0.] * n
    end = 0.

    def call(i, start, compute=0., up=0, down=0):
        link = paths[i]
        finish = max(start, ready[i]) + compute
        if link is None:
            ready[i] = finish
        else:
            # A fast result carries the next poll. Other workers must receive a
            # 204 and send a new poll. Keep the full RTT and raw payload sizes
            # for each actual training RPC, regardless of wire compaction.
            finish += link.rtt_ms + .008 * (up / link.up_mbps + down / link.down_mbps)
            ready[i] = finish if link.fast else finish + link.rtt_ms
        return finish

    def pipeline(start, slots):
        finish = start
        for forward, times in ((True, forward_ms), (False, backward_ms)):
            barrier = finish
            for tokens in slots:
                t = barrier
                payload = tokens * _SLOT_BYTES
                for i in (stages if forward else reversed(stages)):
                    # A uploads activations. C uploads input gradients.
                    upload = forward == (i == 0)
                    t = call(i, t, times[i], payload if upload else 0, 0 if upload else payload)
                finish = max(finish, t)
        return finish

    def bundle(start, slots):
        # One forward and one backward RPC at the head. The optional remote
        # tail computes both directions in a single RPC. No stage overlap.
        payload = sum(slots) * _SLOT_BYTES
        t = call(0, start, _MICROS * forward_ms[0], up=payload)
        t = call(1, t, _MICROS * forward_ms[1])
        if n == 3:
            t = call(2, t, _MICROS * (forward_ms[2] + backward_ms[2]), up=payload, down=payload)
        t = call(1, t, _MICROS * backward_ms[1])
        return call(0, t, _MICROS * backward_ms[0], down=payload)

    schedule = bundle if bundled and n > 1 else pipeline
    slots = SLOTS[offset * _MICROS:(offset + steps) * _MICROS]
    for start in range(0, len(slots), _MICROS):
        end = schedule(end, slots[start:start + _MICROS])
        end = max(call(i, end) for i in stages)  # Adam barrier
        end = max(call(i, end, up=widths[i] * STATE_BYTES) for i in stages)
        # The first remote stage receives a complete replica after all snapshots.
        if n > 1:
            end = call(0, end, down=LAYERS * STATE_BYTES)
    return Estimate(end, tuple(p.name for p in order), cuts,
                    sum(slots) * _SLOT_BYTES * 2 * (n - 1),
                    sum(w for w, link in zip(widths, paths) if link) * STATE_BYTES * steps,
                    LAYERS * STATE_BYTES * steps if n > 1 else 0)


def plans(nodes, links, steps=20, *, bundled=False, offset=0):
    """Rank feasible layouts for the next steps after offset completed updates."""
    if type(bundled) is not bool:
        raise ValueError("Expected a boolean schedule flag")
    if (type(offset) is not int or type(steps) is not int
            or offset < 0 or not 1 <= steps <= len(SLOTS) // _MICROS - offset):
        raise ValueError("Choose a nonempty interval within the first 20 training steps")
    names = {node.name for node in nodes}
    if not 1 <= len(nodes) <= 3 or len(names) != len(nodes):
        raise ValueError("Expected 1 to 3 distinct nodes")
    edges = {}
    for link in links:
        key = link.worker, link.coordinator
        if key in edges or key[0] == key[1] or not set(key) <= names:
            raise ValueError("Duplicate, self or unknown link")
        edges[key] = link
    results = []
    for size in range(1, len(nodes) + 1):
        for order in permutations(nodes, size):
            host = order[size // 2]
            if not host.coordinator:
                continue
            paths = [edges.get((p.name, host.name)) for p in order]
            if paths.count(None) != 1:
                continue
            limits = [p.capacity if i else p.first_capacity for i, p in enumerate(order)]
            for middle in combinations(range(1, LAYERS), size - 1):
                cuts = (0, *middle, LAYERS)
                if all(b - a <= cap for (a, b), cap in zip(pairwise(cuts), limits)):
                    results.append(_simulate(order, cuts, paths, steps, bundled=bundled, offset=offset))
    return sorted(results)
