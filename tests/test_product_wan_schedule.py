"""Compare RPC schedules on the same constrained placement, without MLX or sockets."""
from dataclasses import replace

import pytest

from nexo.product.wan import Link, Node, plans


def _fixed(size, rtt, *, compute=1.0, speed=1e14):
    depth = 24 // size
    nodes = [Node(name, depth if name == "A" else 0, depth, compute, 2 * compute, name == "B")
             for name in "ABC"[:size]]
    links = [Link(n.name, "B", rtt, speed, speed) for n in nodes if not n.coordinator]
    return nodes, links


@pytest.mark.parametrize("size", [2, 3])
def test_bundle_trades_pipeline_overlap_for_fewer_round_trips(size):
    local = _fixed(size, 0)
    far = _fixed(size, 120)
    normal, = plans(*local, steps=1)
    serial, = plans(*local, steps=1, bundled=True)
    assert normal.ms == pytest.approx((4 + size - 1) * (24 // size) * 3)
    assert serial.ms == pytest.approx(4 * 24 * 3)
    assert normal.ms < serial.ms
    assert plans(*far, steps=1, bundled=True)[0].ms < plans(*far, steps=1)[0].ms


@pytest.mark.parametrize("size", [2, 3])
def test_warm_polls_and_replica_barrier(size):
    # With negligible payload and compute, the tail forwards AND backpropagates
    # during one head poll turnaround. The head is on the critical path.
    args = _fixed(size, 100, compute=1e-12)
    first, = plans(*args, steps=1, bundled=True)
    both, = plans(*args, steps=2, bundled=True)
    assert first.ms == pytest.approx(900)  # head: F, B, update, snapshot, replica + 4 polls
    assert both.ms - first.ms == pytest.approx(1000)  # also poll after the first replica


def test_two_stage_directional_goodput_and_replication():
    nodes, _ = _fixed(2, 0)
    plan, = plans(nodes, [Link("A", "B", 0, 50, 10)], steps=1, bundled=True)
    one_way = 590 * 896 * 4
    up = one_way + 12 * 8192 * 12
    down = one_way + 24 * 8192 * 12
    assert plan.ms == pytest.approx(4 * 24 * 3 + .008 * (up / 50 + down / 10))


def test_schedules_preserve_every_feasible_layout_and_tensor_count():
    nodes, links = _fixed(3, 40, speed=80)
    # Permit both orders of the remote stages, then compare ignoring rank and time.
    nodes[2] = replace(nodes[2], first_capacity=8)
    normal = plans(nodes, links)
    bundled = plans(nodes, links, bundled=True)
    assert len(normal) == len(bundled) == 2
    assert {replace(p, ms=0) for p in normal} == {replace(p, ms=0) for p in bundled}
    assert not plans(nodes, links[:1], bundled=True)


def test_one_host_unchanged_and_flag_is_strict():
    nodes = [Node("B", 24, 24, 1.3, 2.9)]
    assert plans(nodes, []) == plans(nodes, [], bundled=True)
    with pytest.raises(ValueError):
        plans(nodes, [], bundled="false")


@pytest.mark.parametrize("head,tail,expected", [
    (False, False, 900), (False, True, 900), (True, False, 700), (True, True, 600),
])
def test_individual_fast_handoff_flags(head, tail, expected):
    nodes, links = _fixed(3, 100, compute=1e-12)
    selected = [replace(links[0], fast=head), replace(links[1], fast=tail)]
    plan, = plans(nodes, selected, steps=1, bundled=True)
    assert plan.ms == pytest.approx(expected)
    assert plan.boundary_bytes == 590*896*4*4


def test_standard_fast_link_keeps_full_dispatch_rtt_and_uses_offset():
    nodes, links = _fixed(2, 100, compute=1e-12)
    fast = [replace(links[0], fast=True)]
    plan, = plans(nodes, fast, steps=1, offset=2)
    assert plan.ms == pytest.approx(1100)  # 8 training + update + snapshot + replica
    assert plan.boundary_bytes == 616*896*4*2
    with pytest.raises(ValueError):
        plans(nodes, fast, steps=1, offset=20)
    with pytest.raises(ValueError):
        replace(links[0], fast=1)
