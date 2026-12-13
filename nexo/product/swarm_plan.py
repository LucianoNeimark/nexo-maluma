"""Choose the next Nexo quantum from a snapshot of calibrated participants."""
import re
from itertools import combinations

from .wan import Estimate, Link, plans
from .wan_lab import _node


_WORKER = re.compile(r"N-[0-9a-f]{8}")


def _worker(name, sample):
    if not isinstance(name, str) or not _WORKER.fullmatch(name):
        raise ValueError("Invalid participant ID")
    if not isinstance(sample, tuple) or len(sample) != 2:
        raise ValueError("Expected a calibration and a link measurement")
    profile, metrics = sample
    if not isinstance(profile, dict) or profile.get("protocol") != "nexo-wan-v2":
        raise ValueError("Swarm requires a v2 participant")
    node = _node(name, profile)
    if node.first_capacity > node.capacity:
        raise ValueError("First stage exceeds participant layer limit")
    if (not isinstance(metrics, dict)
            or type(metrics.get("samples")) is not int or not 1 <= metrics["samples"] <= 20
            or any(type(metrics.get(k)) not in (int, float) or not 0 <= metrics[k] <= 1e12
                   for k in ("rtt_ms", "p95_ms", "up_mbps", "down_mbps"))
            or metrics["p95_ms"] < metrics["rtt_ms"]):
        raise ValueError("Unusable link measurement")
    return node, Link(name, "B", metrics["rtt_ms"], metrics["up_mbps"], metrics["down_mbps"])


def select(local: dict, peers: dict[str, tuple[dict, dict]], contributions: dict[str, int],
           steps: int) -> tuple[Estimate, str] | None:
    """Prefer two workers, then the least-used feasible group, then elapsed time.

    Missing counts start at zero. Departed participants can remain in the
    ledger, but only peers in this snapshot are eligible. A local-only plan
    never counts as a swarm. Return None if the host should wait for peers.
    """
    if type(steps) is not int or not 1 <= steps <= 20:
        raise ValueError("Choose 1 to 20 training steps")
    if not isinstance(local, dict) or not isinstance(peers, dict) or len(peers) > 8:
        raise ValueError("Expected one coordinator and at most eight participants")
    if not isinstance(contributions, dict) or any(
        type(count) is not int or count < 0 for count in contributions.values()
    ):
        raise ValueError("Expected nonnegative integer participation counts")
    host = _node("B", local)
    workers = {name: _worker(name, data) for name, data in peers.items()}

    def priority(group):
        return tuple(sorted(contributions.get(name, 0) for name in group))

    for size in (2, 1):
        best = None
        for group in sorted(combinations(sorted(workers), size), key=priority):
            counts = priority(group)
            # Once a group fits, only equal-priority groups can improve on it.
            if best is not None and counts != best[0]:
                break
            nodes, links = zip(*(workers[name] for name in group))
            for bundled in (False, True):
                ranked = plans([host, *nodes], links, steps, bundled=bundled)
                plan = next((p for p in ranked if len(p.stages) == size + 1), None)
                if plan is not None and (best is None or plan.ms < best[1].ms):
                    best = counts, plan, "bundled" if bundled else "standard"
        if best is not None:
            return best[1], best[2]
    return None
