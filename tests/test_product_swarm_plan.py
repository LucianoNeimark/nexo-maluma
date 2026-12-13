"""Swarm placement over CPU-only synthetic profiles."""
from copy import deepcopy

import pytest

from nexo.product.swarm_plan import select

IDS = tuple(f"N-{i:08x}" for i in range(1, 10))


def _profile(name="B", cap=8):
    return dict(name=name, first_capacity=cap, capacity=cap, forward_ms=1, backward_ms=2,
                peak_mib=512, ram_mib=8192, coordinator=name == "B",
                protocol="nexo-wan-v1" if name == "B" else "nexo-wan-v2")


def _peers(count, cap=8, rtt=1):
    return {name: (_profile(name, cap), dict(samples=5, rtt_ms=rtt, p95_ms=rtt,
                                           up_mbps=1000, down_mbps=1000))
            for name in IDS[:count]}


def test_one_worker_and_no_local_fallback():
    assert select(_profile(cap=24), {}, {}, 1) is None
    assert select(_profile(), _peers(1), {}, 1) is None
    plan, protocol = select(_profile(cap=12), _peers(1, 12), {}, 1)
    assert plan.stages == (IDS[0], "B")
    assert plan.cuts == (0, 12, 24)
    assert protocol == "standard"


@pytest.mark.parametrize("rtt,transport", [(0, "standard"), (120, "bundled")])
def test_link_measurement_changes_protocol_and_honors_head(rtt, transport):
    peers = _peers(2, rtt=rtt)
    peers[IDS[0]][0]["first_capacity"] = 0
    plan, protocol = select(_profile(), peers, {}, 2)
    assert plan.stages == (IDS[1], "B", IDS[0])
    assert plan.cuts == (0, 8, 16, 24)
    assert protocol == transport


def test_rotate_even_if_one_worker_would_be_faster():
    peers = _peers(4, 12)
    for name in IDS[:2]:
        peers[name][1].update(rtt_ms=140, p95_ms=200)
    pristine = deepcopy(peers)
    ledger = {}
    first, _ = select(_profile(cap=12), peers, ledger, 1)
    assert set(first.stages) == {"B", *IDS[2:4]}
    assert ledger == {}
    ledger = {n: 1 for n in first.stages if n != "B"}
    second, _ = select(_profile(cap=12), peers, ledger, 1)
    assert set(second.stages) == {"B", *IDS[:2]}
    assert peers == pristine
    assert ledger == {n: 1 for n in IDS[2:4]}


def test_disconnect_and_rejoin_use_only_live_peers():
    peers = _peers(2, 12)
    departed = peers.pop(IDS[0])
    ledger = {IDS[0]: 2}
    next_plan, _ = select(_profile(cap=12), peers, ledger, 1)
    assert next_plan.stages == (IDS[1], "B")
    peers[IDS[0]] = departed
    restored, _ = select(_profile(cap=12), peers, ledger, 1)
    assert set(restored.stages) == {"B", *IDS[:2]}


def test_skip_infeasible_fairness_tier_and_rotate_eight():
    peers = _peers(8)
    peers[IDS[0]][0].update(capacity=7, first_capacity=7)
    counts = {name: 2 for name in IDS[1:8]}
    plan, _ = select(_profile(), peers, counts, 1)
    assert IDS[0] not in plan.stages
    assert len(plan.stages) == 3
    assert select(_profile(cap=7), peers, counts, 1) is None


@pytest.mark.parametrize("field,invalid", [
    ("coordinator", True), ("name", "B"), ("protocol", "nexo-wan-v1"),
    ("ram_mib", 32), ("capacity", 25), ("backward_ms", float("inf")),
    ("rtt_ms", float("nan")), ("up_mbps", 0), ("samples", True), ("p95_ms", .5),
])
def test_reject_invalid_telemetry(field, invalid):
    peers = _peers(2)
    node, metrics = peers[IDS[0]]
    (node if field in node else metrics)[field] = invalid
    with pytest.raises(ValueError):
        select(_profile(), peers, {}, 1)


@pytest.mark.parametrize("peers,counts,steps", [
    (_peers(9), {}, 1), ({"B": (_profile(), {})}, {}, 1), ({"oops": None}, {}, 1),
    (_peers(1), {IDS[0]: -1}, 1), (_peers(2), {IDS[0]: False}, 1),
    ({}, {}, 0), ({}, {}, True), ({}, {}, 21),
])
def test_invalid_input(peers, counts, steps):
    with pytest.raises(ValueError):
        select(_profile(), peers, counts, steps)


def test_legacy_select_respects_worker_capability_handoff_and_offset():
    peers = _peers(2, cap=12, rtt=100)
    for profile, metrics in peers.values():
        profile["stage_limit"] = 2
        metrics["up_mbps"] = metrics["down_mbps"] = 1e12
    peers[IDS[1]][1]["fast"] = True
    plan, _ = select(_profile(cap=12), peers, {}, steps=1, offset=2)
    assert plan.stages == (IDS[1], "B")
    assert plan.boundary_bytes == 616 * 896 * 4 * 2
    with pytest.raises(ValueError):
        select(_profile(), peers, {}, steps=2, offset=19)
