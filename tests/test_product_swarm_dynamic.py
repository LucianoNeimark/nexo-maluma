"""CPU-only placement, star traffic and failover checks."""
from copy import deepcopy
from itertools import pairwise

import pytest

from nexo.product import swarm_dynamic as dynamic, wan
from nexo.product.swarm_plan import _worker
from nexo.product.wan_lab import _node

IDS = [f"N-{i:08x}" for i in range(9)]


def profile(name="B", cap=12):
    return dict(name=name, first_capacity=cap, capacity=cap, forward_ms=1, backward_ms=2,
                peak_mib=512, ram_mib=8192, coordinator=name == "B", protocol="nexo-wan-v2")


def group(n, cap=12, *, rtt=1, speed=1000):
    return {name: (profile(name, cap), dict(samples=5, rtt_ms=rtt, p95_ms=rtt*1.25,
                                            up_mbps=speed, down_mbps=speed))
            for name in IDS[:n]}


@pytest.mark.parametrize("stages,cap", [(4, 6), (5, 5), (9, 3)])
def test_required_stage_count_and_star_legs(stages, cap):
    local = profile(cap=cap)
    peers = group(stages-1, cap)
    if stages == 9:
        # Even a single unavailable participant would leave less than 24 layers.
        local = profile(cap=2)
        for _, (node, _) in list(peers.items())[-2:]:
            node.update(capacity=2, first_capacity=2)
    assert dynamic.choose(local, peers, 2, max_stages=stages-1) is None
    plan, transport = dynamic.choose(local, peers, 2)
    assert transport in ("standard", "bundled")
    assert len(plan.stages) == stages and set(plan.stages) == {"B", *peers}
    assert plan.coordinator == "B" and plan.cuts[0] == 0 and plan.cuts[-1] == 24
    for name, (start, stop) in zip(plan.stages, pairwise(plan.cuts)):
        node = local if name == "B" else peers[name][0]
        assert 1 <= stop-start <= node["first_capacity" if not start else "capacity"]
    # Two cuts incident to B take one hop. Other cuts take two hops each.
    assert plan.boundary_bytes == (2*stages-4)*2*sum(wan.SLOTS[:8])*896*4
    assert plan.replica_bytes == 2*24*wan.STATE_BYTES
    assert plan.snapshot_bytes == 2*(24-(plan.cuts[stages//2+1]-plan.cuts[stages//2]))*wan.STATE_BYTES


def test_bundled_remote_middle_uses_both_directions_on_both_passes():
    slots = []
    for i, (role, up, down) in enumerate([("head", 125, 270), ("middle", 610, 51),
                                           ("local", 0, 0), ("tail", 74, 490)]):
        name = "B" if role == "local" else IDS[i]
        node = _node(name, profile(name, 6))
        link = None if name == "B" else wan.Link(name, "B", 0, up, down)
        slots.append(dynamic._slot(node, link, 0, role, 590*896*4, True))
    result = dynamic._estimate(slots, (6, 6, 6, 6), 1, True)
    rate = 1/125 + 1/270 + 2*(1/610+1/51) + 1/74 + 1/490
    traffic = 590*896*4*rate + 6*wan.STATE_BYTES/74 + 24*wan.STATE_BYTES/270
    assert result.ms == pytest.approx(4*24*3 + .008*traffic)


def test_standard_microbatches_overlap():
    plan, mode = dynamic.choose(profile(cap=6), group(3, 6, rtt=0, speed=1e12), 1)
    assert mode == "standard"
    assert plan.ms == pytest.approx((4+4-1)*6*3)


@pytest.mark.parametrize("n,cap,rtt", [(1, 24, 1), (2, 24, 1), (2, 12, 120), (2, 8, 1)])
def test_small_team_scores_match_exhaustive_reference(n, cap, rtt):
    local = profile(cap=cap)
    peers = group(n, cap, rtt=rtt)
    nodes, links = zip(*[_worker(k, v) for k, v in peers.items()])
    candidates = [(p, mode) for mode in ("standard", "bundled")
                  for p in wan.plans([_node("B", local), *nodes], links, 2, bundled=mode == "bundled")
                  if len(p.stages) > 1]
    got = dynamic.choose(local, peers, 2)
    assert got in candidates
    assert got[0].ms == pytest.approx(min(c[0].ms for c in candidates))


def test_ties_stable_and_fallback_groups_disjoint():
    peers = group(8)
    untouched = deepcopy(peers)
    a = dynamic.cluster(profile(), peers, 2)
    b = dynamic.cluster(profile(), dict(reversed(list(peers.items()))), 2)
    assert a == b and a[0] == dynamic.choose(profile(), peers, 2)
    names = [name for plan, _ in a for name in plan.stages if name != "B"]
    assert len(names) == len(set(names)) == 8
    assert peers == untouched


def test_exclude_slow_workers_and_reject_unachievable_rpc():
    peers = group(4)
    for name in IDS[:2]:
        peers[name][1].update(rtt_ms=450, p95_ms=500)
    plan, _ = dynamic.choose(profile(), peers, 2)
    assert not set(plan.stages).intersection(IDS[:2])
    assert dynamic.choose(profile(), group(1, rtt=55000), 2) is None
    # Too little downlink for the full replica, even with low RTT.
    peers = group(1)
    peers[IDS[0]][1]["down_mbps"] = .1
    assert dynamic.choose(profile(), peers, 2) is None


def test_no_first_layer_capacity_and_no_local_only_plan():
    peers = group(3, 6)
    for node, _ in peers.values():
        node["first_capacity"] = 0
    assert dynamic.choose(profile(cap=24), peers, 1) is None
    peers[IDS[2]][0]["first_capacity"] = 6
    assert dynamic.choose(profile(cap=6), peers, 1)[0].stages[0] == IDS[2]
    assert dynamic.choose(profile(cap=24), {}, 1) is None
    assert dynamic.cluster(profile(), {}, 1) == []


def test_previous_rescored_until_material_slowdown_or_departure():
    peers = group(2)
    prior = ((IDS[1], "B"), (0, 12, 24), "standard")
    peers[IDS[1]][1].update(rtt_ms=1.01)
    selected = dynamic.choose(profile(), peers, 1, max_stages=2, previous=prior)
    assert selected[0].stages == prior[0]
    assert selected[0].ms > dynamic.choose(profile(), peers, 1, max_stages=2)[0].ms
    peers[IDS[1]][1].update(rtt_ms=400, p95_ms=500)
    assert dynamic.choose(profile(), peers, 1, max_stages=2, previous=prior)[0].stages[0] == IDS[0]
    del peers[IDS[1]]
    assert dynamic.choose(profile(), peers, 1, previous=prior)[0].stages[0] == IDS[0]


@pytest.mark.parametrize("key,bad", [("ram_mib", float("nan")), ("forward_ms", float("inf")),
                                     ("p95_ms", float("nan")), ("up_mbps", float("-inf"))])
def test_invalid_telemetry(key, bad):
    peers = group(1)
    node, metrics = peers[IDS[0]]
    (node if key in node else metrics)[key] = bad
    with pytest.raises(ValueError):
        dynamic.choose(profile(), peers, 1)


@pytest.mark.parametrize("minimum,maximum", [(1, 3), (2, 10), (4, 3), (True, 4)])
def test_invalid_stage_limits(minimum, maximum):
    with pytest.raises(ValueError):
        dynamic.choose(profile(), group(2), 1, min_stages=minimum, max_stages=maximum)


def test_legacy_worker_loses_previous_placement_above_its_stage_limit():
    local = profile(cap=6)
    peers = group(3, cap=6)
    original, transport = dynamic.choose(local, peers, 2)
    previous = (original.stages, original.cuts, transport)
    assert len(original.stages) == 4
    for index in (0, 1, 3):
        current = deepcopy(peers)
        old = original.stages[index]
        current[old][0]["stage_limit"] = 3
        assert dynamic.choose(local, current, 2, previous=previous) is None
        current[IDS[3]] = group(4, cap=6)[IDS[3]]
        replacement, _ = dynamic.choose(local, current, 2, min_stages=4, previous=previous)
        assert old not in replacement.stages and IDS[3] in replacement.stages
    # An older participant is still eligible for a smaller group.
    older = group(2, cap=8)
    for worker, _ in older.values():
        worker["stage_limit"] = 3
    assert len(dynamic.choose(profile(cap=8), older, 1)[0].stages) == 3


@pytest.mark.parametrize("bad", [None, True, 0, 10, 3.0, "9"])
def test_worker_stage_limit_is_a_strict_capability(bad):
    peers = group(1)
    peers[IDS[0]][0]["stage_limit"] = bad
    with pytest.raises(ValueError):
        dynamic.choose(profile(), peers, 1)


@pytest.mark.parametrize("stages", [2, 3, 4, 6])
def test_piggyback_removes_rearm_only_and_keeps_raw_bytes(stages):
    local = profile(cap=24//stages)
    peers = group(stages-1, cap=24//stages, rtt=100, speed=1e12)
    for node in [local, *(p for p, m in peers.values())]:
        node.update(forward_ms=1e-10, backward_ms=1e-10)
    old, _ = dynamic.choose(local, peers, 1)
    for _, metrics in peers.values():
        metrics["fast"] = True
    fast, transport = dynamic.choose(local, peers, 1)
    # Two RPCs at the head and every remote middle, one at the remote tail.
    # Then one RTT each for parallel Adam, parallel snapshots and one replica.
    training_rpcs = 2 if stages == 2 else 2*(stages-2) + 1
    assert transport == "bundled"
    assert fast.ms == pytest.approx((training_rpcs+3)*100)
    assert fast.ms < old.ms
    assert (fast.boundary_bytes, fast.snapshot_bytes, fast.replica_bytes) == (
        old.boundary_bytes, old.snapshot_bytes, old.replica_bytes)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_offset_advances_both_prior_and_new_estimates(n):
    local = profile(cap=24//n)
    peers = group(n-1, cap=24//n)
    first, transport = dynamic.choose(local, peers, 1)
    old = (first.stages, first.cuts, transport)
    next_plan, _ = dynamic.cluster(local, peers, 1, offset=2, previous=old)[0]
    assert next_plan.boundary_bytes == sum(wan.SLOTS[8:12])*896*4*2*(1 if n == 2 else 2*n-4)
    assert next_plan.boundary_bytes > first.boundary_bytes and next_plan.ms > first.ms


def test_mixed_links_and_offsets_are_isolated_across_calls():
    from concurrent.futures import ThreadPoolExecutor

    local = profile(cap=6)
    base = group(3, cap=6, rtt=100)
    before = deepcopy(base)
    mixed = deepcopy(base)
    mixed[IDS[0]][1]["fast"] = True
    full = deepcopy(base)
    for _, m in full.values():
        m["fast"] = True
    cases = [(base, 0), (mixed, 2), (full, 6), (base, 15)]

    def run(args):
        peers, offset = args
        return dynamic.choose(local, peers, 2, offset=offset)

    expected = list(map(run, cases))
    assert run((full, 0))[0].ms < run((mixed, 0))[0].ms < run((base, 0))[0].ms
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(run, cases*3)) == expected*3
    assert base == before


@pytest.mark.parametrize("offset", [-1, True, 1.5, 19, 20])
def test_offset_must_fit_remaining_epoch(offset):
    with pytest.raises(ValueError):
        dynamic.choose(profile(), group(1), 2, offset=offset)
