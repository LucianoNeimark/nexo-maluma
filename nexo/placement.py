"""Estimate one prefix/tail step on a directed link, with hard byte budgets."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Node:
    name: str
    budget: int
    speed: float


@dataclass(frozen=True)
class Link:
    rtt_ms: float
    mbps: float


def _finite(x: float) -> bool:
    return type(x) in (float, int) and isfinite(x)


def choose_pair(
    nodes: list[Node], links: dict[tuple[str, str], Link],
    prefix_bytes: int, tail_bytes: int, transfer_bytes: int,
) -> tuple[Node, Node]:
    """Minimize estimated ms, breaking ties by the ordered pair of node names.

    Speed 1 models 1 GB/s of effective stage processing. transfer_bytes covers
    both messages of one round trip at the given rate in decimal megabits/s.
    """
    if any(type(n) is not int or n < 0 for n in (prefix_bytes, tail_bytes, transfer_bytes)):
        raise ValueError("expected nonnegative integer byte counts")
    by_name = {}
    for node in nodes:
        if not isinstance(node.name, str) or not node.name.strip() or node.name in by_name:
            raise ValueError("expected distinct nonempty node names")
        if type(node.budget) is not int or node.budget < 0:
            raise ValueError("invalid byte budget")
        if not _finite(node.speed) or node.speed <= 0:
            raise ValueError("invalid node speed")
        by_name[node.name] = node

    best = None
    for (src, dst), link in links.items():
        if not _finite(link.rtt_ms) or link.rtt_ms < 0 or not _finite(link.mbps) or link.mbps <= 0:
            raise ValueError("invalid link metrics")
        if src == dst or src not in by_name or dst not in by_name:
            continue
        a, b = by_name[src], by_name[dst]
        if prefix_bytes > a.budget or tail_bytes > b.budget:
            continue
        compute_ms = (prefix_bytes / a.speed + tail_bytes / b.speed) / 1e6
        network_ms = link.rtt_ms + transfer_bytes * 8 / 1000 / link.mbps
        candidate = (compute_ms + network_ms, src, dst)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("no feasible directed pair")
    return by_name[best[1]], by_name[best[2]]
