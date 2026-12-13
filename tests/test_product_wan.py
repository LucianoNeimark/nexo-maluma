"""Planner contracts. CPU only, no tokenizers, weights, sockets or GPU."""
import json
from itertools import permutations
from pathlib import Path

import pytest

from nexo.product.wan import Link, Node, plans


def group(rtt=1, rate=200):
    nodes = [Node(name, 8, 8, 1, 2, name == "B") for name in "ABC"]
    links = [Link(name, "B", rtt, rate, rate) for name in "AC"]
    return nodes, links


def test_training_payloads_match_754fe52():
    p = plans(*group())[0]
    assert p.cuts == (0, 8, 16, 24)
    assert p.boundary_bytes == 169_537_536
    assert p.snapshot_bytes == 31_457_280
    assert p.replica_bytes == 47_185_920
    # Instrumented two-step loopback trial. HTTP headers and metadata excluded.
    assert plans(*group(), steps=2)[0].boundary_bytes == 16_916_480


def test_one_machine_has_no_transport_and_needs_embedding_capacity():
    assert not plans([Node("A", 23, 24, 1, 2)], [])
    p, = plans([Node("A", 24, 24, 1, 2)], [], steps=1)
    assert p.ms == 4 * 24 * 3
    assert p.boundary_bytes == p.snapshot_bytes == p.replica_bytes == 0


def test_two_stages_overlap_and_count_single_network_boundary():
    nodes = [Node("A", 12, 12, 1, 2, False), Node("B", 8, 12, 1, 2)]
    p, = plans(nodes, [Link("A", "B", 0, 1e14, 1e14)], steps=1)
    assert p.cuts == (0, 12, 24)
    assert p.ms == pytest.approx((4 + 1) * 12 * 3)
    assert p.boundary_bytes == 4_229_120
    assert p.snapshot_bytes == 12 * 8192 * 12
    assert p.replica_bytes == 24 * 8192 * 12


def test_missing_routes_are_never_inferred():
    nodes, links = group()
    assert not plans(nodes, links[:1])
    assert not plans(nodes, [links[0], Link("B", "C", 2, 200, 200)])
    assert {p.coordinator for p in plans(nodes, links)} == {"B"}
    assert not plans([Node("A", 24, 24, 1, 1, False)], [])


def test_slow_downlink_avoids_receiving_replica():
    nodes, links = group()
    p, other = plans(nodes, [Link("A", "B", 1, 200, 5), links[1]])
    assert p.stages == ("C", "B", "A")
    assert p.ms < other.ms
    assert p.ms > plans(*group())[0].ms
    assert plans(*group(rtt=120))[0].ms > plans(*group())[0].ms


def test_complete_search_includes_single_host_and_all_cuts():
    nodes = [Node(name, 24, 24, 1, 2) for name in "ABC"]
    links = [Link(a, b, 120, 30, 30) for a, b in permutations("ABC", 2)]
    options = plans(nodes, links, steps=1)
    assert len(options) == 3 + 6 * 23 + 6 * 253
    assert options[0].stages == ("A",)
    assert len({p.boundary_bytes for p in options if len(p.stages) == 3}) == 1


def test_example_selects_two_nodes():
    path = Path(__file__).resolve().parents[1] / "examples/product/wan.json"
    data = json.loads(path.read_text())
    options = plans([Node(**n) for n in data["nodes"]], [Link(**e) for e in data["links"]])
    assert options[0].stages == ("A", "B")
    assert options[0].cuts == (0, 12, 24)


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timing_or_capacity_is_rejected(bad):
    with pytest.raises(ValueError):
        Link("A", "B", 2, bad, 20)
    with pytest.raises(ValueError):
        Node("A", 12, 24, bad, 2)
    with pytest.raises(ValueError):
        plans(*group(), steps=bad)


def test_ambiguous_inputs_rejected():
    nodes, links = group()
    with pytest.raises(ValueError):
        plans(nodes, links * 2)
    with pytest.raises(ValueError):
        plans(nodes, [Link("D", "B", 1, 30, 30)])
    with pytest.raises(ValueError):
        plans([nodes[0], nodes[0]], [])
