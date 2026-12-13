"""Measured star placement for the 24-layer Qwen classifier.

B always computes the middle stage and relays every remote-to-remote transfer.
Times include polling, microbatches, Adam barriers, snapshots and replica ACKs.
Rates represent concurrent, worker-relative measurements. We omit startup,
repartition, validation, disk, framing, connection ramp-up and further contention.
Piggybacked results eliminate the next poll delay only on negotiated links. The
probe itself still uses two RTTs. Bytes assume uncompressed FP32 throughout.
The bounded search is a heuristic, not a guarantee of a global optimum.
"""
from dataclasses import dataclass
from itertools import accumulate

from . import wan
from .swarm_plan import _stage_limit, _worker
from .wan_lab import _node

_LAYERS = wan.LAYERS
_TIMEOUT_MS = 60_000  # Pipeline.call timeout in the training path
_PAYLOADS = tuple(tuple(t * wan.MVP.hidden * 4 for t in wan.SLOTS[i:i+4])
                  for i in range(0, len(wan.SLOTS), 4))
_SWITCH_GAIN = .05


@dataclass(frozen=True)
class _Slot:
    node: wan.Node
    link: wan.Link | None
    limit: int
    wire: float       # ms per byte of boundary activations + returning gradient
    overhead: float   # approximate per-microbatch cost used only to seed widths
    stage_limit: int = 9

    @property
    def unit(self):
        return self.node.forward_ms + self.node.backward_ms


def _slot(node, link, p95, role, payload, bundled, stage_limit=9):
    """Keep only widths whose largest predicted RPC fits the pipeline timeout."""
    first, last = role == "head", role == "tail"
    cap = node.first_capacity if first else node.capacity
    up = .008 / link.up_mbps if link else 0.
    down = .008 / link.down_mbps if link else 0.
    # Forward receives inputs except at the head and sends outputs except at
    # the tail. Backward reverses those directions. Local B has zero wire cost.
    f = (0 if first else down) + (0 if last else up)
    b = (0 if first else up) + (0 if last else down)
    count = 4 if bundled and link else 1
    budget = _TIMEOUT_MS - p95
    if first and down * _LAYERS * wan.STATE_BYTES >= budget:
        return None
    while cap:
        forward = cap * node.forward_ms * count + f * payload
        backward = cap * node.backward_ms * count + b * payload
        longest = forward + backward if last and bundled else max(forward, backward)
        if max(longest, up * cap * wan.STATE_BYTES) < budget:
            break
        cap -= 1
    if not cap:
        return None
    rtt = link.rtt_ms if link else 0.
    overhead = (2 if link and link.fast else 4)*rtt + (f+b)*payload/count
    return _Slot(node, link, cap, f+b, overhead, stage_limit)


def _orders(pool, n):
    """Try every endpoint pair, then fill interior slots by measured service time.

    Reserve enough capacity for the remaining layers before accepting a fast
    volunteer. Interior workers have the same two network legs in both directions.
    """
    host = pool["local"]["B"]
    middle = sorted((s for s in pool["middle"].values() if s.stage_limit >= n),
                    key=lambda s: (s.overhead + s.unit * _LAYERS/n, s.node.name))
    for first in pool["head"].values():
        if first.stage_limit < n:
            continue
        if n == 2:
            if first.limit + host.limit >= _LAYERS:
                yield first, host
            continue
        for last in pool["tail"].values():
            if last.stage_limit < n or first.node.name == last.node.name:
                continue
            needed = _LAYERS - host.limit - first.limit - last.limit
            left = n - 3
            selected = [first]
            if left:
                available = [s for s in middle if s.node.name not in (first.node.name, last.node.name)]
                for i, slot in enumerate(available):
                    suffix = sorted((s.limit for s in available[i+1:]), reverse=True)
                    if needed > slot.limit + sum(suffix[:left-1]):
                        continue
                    selected.append(slot)
                    needed -= slot.limit
                    left -= 1
                    if not left:
                        break
            if not left and needed <= 0:
                selected.append(last)
                selected.insert(n//2, host)
                yield tuple(selected)


def _widths(order, bundled):
    """One layer minimum. Balance pipeline service times or minimize serial work."""
    widths = [1] * len(order)
    # Bundles execute serially, but snapshots in parallel. Use the per-layer
    # upload as a seed penalty; exact timing below models their true overlap.
    def cost(i):
        slot = order[i]
        if bundled:
            upload = .008 * wan.STATE_BYTES / slot.link.up_mbps if slot.link else 0.
            return 4*slot.unit + upload, -i
        return slot.overhead + slot.unit * (widths[i]+1), -i

    for _ in range(_LAYERS - len(order)):
        possible = (i for i, slot in enumerate(order) if widths[i] < slot.limit)
        widths[min(possible, key=cost)] += 1
    return tuple(widths)


def _estimate(order, widths, steps, bundled, *, offset=0):
    """Simulate serialized RPCs per worker and a common Adam barrier per update."""
    n = len(order)
    cuts = tuple(accumulate(widths, initial=0))
    if n <= 3:
        return wan._simulate([s.node for s in order], cuts, [s.link for s in order],
                             steps, bundled=bundled, offset=offset)
    ids = range(n)
    fwd = [s.node.forward_ms*w for s, w in zip(order, widths)]
    bwd = [s.node.backward_ms*w for s, w in zip(order, widths)]
    rtt = [s.link.rtt_ms if s.link else 0. for s in order]
    rearm = [s.link.rtt_ms if s.link and not s.link.fast else 0. for s in order]
    up = [.008/s.link.up_mbps if s.link else 0. for s in order]
    down = [.008/s.link.down_mbps if s.link else 0. for s in order]
    forward = [up[0], *(s.wire / 2 for s in order[1:-1]), down[-1]]
    backward = [down[0], *(s.wire / 2 for s in order[1:-1]), up[-1]]
    ready = [0.] * n

    def call(i, start, duration=0.):
        end = max(start, ready[i]) + duration + rtt[i]
        ready[i] = end + rearm[i]
        return end

    end = 0.
    window = _PAYLOADS[offset:offset+steps]
    for payloads in window:
        if bundled:
            size = sum(payloads)
            for i in range(n-1):
                end = call(i, end, 4*fwd[i] + forward[i]*size)
            end = call(n-1, end, 4*(fwd[-1]+bwd[-1]) + (up[-1]+down[-1])*size)
            for i in range(n-2, -1, -1):
                end = call(i, end, 4*bwd[i] + backward[i]*size)
        else:
            for sequence, compute, rates in ((ids, fwd, forward), (ids[::-1], bwd, backward)):
                barrier = end
                for size in payloads:
                    t = barrier
                    for i in sequence:
                        t = call(i, t, compute[i] + rates[i]*size)
                    end = max(end, t)
        end = max(call(i, end) for i in ids)
        end = max(call(i, end, widths[i]*wan.STATE_BYTES*up[i]) for i in ids)
        end = call(0, end, _LAYERS*wan.STATE_BYTES*down[0])

    # Count remote tensor legs, not just logical cuts. A cut between two
    # remote stages moves twice because both RPCs pass through B.
    hops = 2*n-4
    boundary = sum(map(sum, window)) * 2 * hops
    return wan.Estimate(end, tuple(s.node.name for s in order), cuts, boundary,
                        (_LAYERS-widths[n//2])*wan.STATE_BYTES*steps,
                        _LAYERS*wan.STATE_BYTES*steps)


def _refine(order, widths, bundled, offset=0):
    """Refine short chains by bisection-sized moves and longer chains by one-layer transfers."""
    best = _estimate(order, widths, 1, bundled, offset=offset)
    distances = (8, 4, 2, 1, 1) if len(order) <= 3 else (1, 1, 1, 1)
    for distance in distances:
        winner = widths
        for i, source in enumerate(widths):
            if source <= distance:
                continue
            for j, slot in enumerate(order):
                if i == j or widths[j]+distance > slot.limit:
                    continue
                variant = list(widths)
                variant[i] -= distance
                variant[j] += distance
                estimate = _estimate(order, variant, 1, bundled, offset=offset)
                if estimate < best:
                    best, winner = estimate, tuple(variant)
        if distance == 1 and winner == widths:
            break
        widths = winner
    return widths


def _prior(previous, pool, transport, steps, minimum, maximum, offset=0):
    if previous is None:
        return None
    names, cuts, old = previous
    n = len(names)
    if (old != transport or not minimum <= n <= maximum or len(cuts) != n+1
            or len(set(names)) != n or names[n//2] != "B"
            or any(type(c) is not int for c in cuts) or cuts[0] != 0 or cuts[-1] != _LAYERS):
        return None
    order, widths = [], []
    for i, name in enumerate(names):
        role = "local" if i == n//2 else "head" if i == 0 else "tail" if i == n-1 else "middle"
        slot = pool[role].get(name)
        width = cuts[i+1]-cuts[i]
        if not slot or slot.stage_limit < n or not 1 <= width <= slot.limit:
            return None
        order.append(slot)
        widths.append(width)
    return _estimate(order, widths, steps, transport == "bundled", offset=offset)


def choose(local, peers, steps, *, min_stages=2, max_stages=9, previous=None, offset=0):
    """Choose a measured worker subset, a contiguous split and a wire schedule.

    Offset counts committed updates before this window. A worker stage_limit
    applies to the whole pipeline, including B, even for a previous placement.
    Candidates with a predicted p95 RPC over the deadline stay on standby.
    Screen one order per endpoint pair and refine a shortlist per group size,
    then rescore for the requested steps. Require a 5% gain to change a valid
    previous (names, cuts, transport). A missing or infeasible peer loses priority.
    """
    if (not isinstance(local, dict) or not isinstance(peers, dict) or len(peers) > 8
            or any(type(v) is not int for v in (min_stages, max_stages, steps, offset))
            or not 2 <= min_stages <= max_stages <= 9 or offset < 0 or not 1 <= steps <= len(_PAYLOADS)-offset):
        raise ValueError("Expected 2–9 stages, 1–20 steps and up to eight measured peers")
    host = _node("B", local)
    verified = {name: _worker(name, sample) for name, sample in peers.items()}
    limits = {name: _stage_limit(data[0]) for name, data in peers.items()}
    local_slot = _slot(host, None, 0, "local", 0, False)
    if not local_slot:
        return None
    maximum = min(max_stages, len(peers)+1, _stage_limit(local))
    ranked = []
    retained = None
    for bundled, transport in ((False, "standard"), (True, "bundled")):
        payload = max((sum if bundled else max)(row) for row in _PAYLOADS[offset:offset+steps])
        pool = {"local": {"B": local_slot}}
        for role in ("head", "middle", "tail"):
            pool[role] = {}
            for name in sorted(verified):
                node, link = verified[name]
                slot = _slot(node, link, peers[name][1]["p95_ms"], role, payload, bundled, limits[name])
                if slot:
                    pool[role][name] = slot

        old = _prior(previous, pool, transport, steps, min_stages, maximum, offset)
        if old:
            retained = old, transport
        for n in range(min_stages, maximum+1):
            seeds = []
            for order in _orders(pool, n):
                widths = _widths(order, bundled)
                est = _estimate(order, widths, 1, bundled, offset=offset)
                seeds.append((est, order, widths))
            # Consider every possible single peer. The shortlist shrinks as
            # the stage count and the cost of each local exchange increase.
            keep = 8 if n == 2 else 3 if n == 3 else 1
            for _, order, widths in sorted(seeds, key=lambda x: x[0])[:keep]:
                refined = _refine(order, widths, bundled, offset)
                for proposal in dict.fromkeys((widths, refined)):
                    ranked.append((_estimate(order, proposal, steps, bundled, offset=offset), transport))
    if not ranked:
        return retained
    best = min(ranked, key=lambda x: (x[0], x[1] == "bundled"))
    if retained and best[0].ms >= retained[0].ms*(1-_SWITCH_GAIN):
        return retained
    return best


def cluster(local, peers, steps, *, min_stages=2, max_stages=9, previous=None, offset=0):
    """Rank disjoint-worker fallback groups sharing B. They are alternatives, not parallel runs."""
    if not isinstance(peers, dict):
        raise ValueError("Expected measured peer profiles")
    remaining = dict(peers)
    groups = []
    while True:
        result = choose(local, remaining, steps, min_stages=min_stages, max_stages=max_stages,
                        previous=previous if not groups else None, offset=offset)
        if result is None:
            return groups
        groups.append(result)
        for name in result[0].stages:
            remaining.pop(name, None)
