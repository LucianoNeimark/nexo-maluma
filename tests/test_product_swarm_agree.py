"""Placement admission never downloads a shard or starts an MLX training job."""
import asyncio
import json

import pytest

from nexo.pipeline.large import QWEN14
from nexo.product.swarm_agree import Offer, _round, agree
from nexo.product.swarm_capacity import Table, _CUTS, stage_cost

A, C = "N-12340000", "N-12340001"


def table():
    costs = {(i, start, end): ((end - start) << 29, (i + 1,))
             for cuts in _CUTS for i, (start, end) in enumerate(zip(cuts, cuts[1:]))}
    return Table({str(i): 4000000000 for i in range(1, 4)}, costs)


def budget():
    return dict(ram_mib=12500, disk_mib=6000, cached=[])


class Hub:
    decision = None

    def __init__(self, t):
        self.nodes = {A: Offer(t, budget), C: Offer(t, budget)}

    def available(self):
        return self.nodes.keys()

    async def call(self, name, meta, arrays, timeout):
        return self.nodes[name].execute(json.loads(json.dumps(meta)), arrays)


def test_agreement():
    t = table()
    host = Offer(t, budget)
    hub = Hub(t)
    plan = asyncio.run(agree(hub, host, wait=1, progress=None))
    assert [0, 16, 32, 48] == plan["cuts"]
    assert host.accepted == plan["nodes"]["B"]
    for node, peer in hub.nodes.items():
        assert peer.accepted == plan["nodes"][node]
        assert peer.attempt[1] == hub.decision


def test_lost_disk_before_final_ack_then_recover():
    t = table()
    host, hub = Offer(t, budget), Hub(t)
    data = iter([budget(), budget(), dict(budget(), disk_mib=0)])
    hub.nodes[C].read = lambda: next(data)
    assert asyncio.run(_round(hub, host, hub.available())) is None
    assert hub.decision is None
    hub.nodes[C].read = budget
    assert asyncio.run(_round(hub, host, hub.available()))["stages"] == [A, "B", C]
    assert hub.decision is not None


def test_lost_ack_does_not_publish_peer_assignment():
    t = table()
    host, hub = Offer(t, budget), Hub(t)
    assert asyncio.run(_round(hub, host, hub.available()))
    hub.nodes[A].execute(dict(run="a"*32, attempt="b"*32, stage=0, step=0, op="finish"), {})
    assert hub.nodes[A].finished and hub.nodes[A].accepted is None


def test_recompute_and_reject_wrong_offer_or_revision():
    t = table()
    peer = Offer(t, budget)
    meta = dict(run="a"*32, attempt="b"*32, stage=0, step=0, revision=QWEN14["revision"])
    cuts = [0, 16, 32, 48]
    cost = stage_cost(t, cuts, 0, [])
    peer.execute(dict(meta, op="probe"), {})
    result, _ = peer.execute(dict(meta, op="propose", cuts=cuts, cost=dict(cost, ram_mib=1)), {})
    assert not result["ready"]
    with pytest.raises(ValueError):
        peer.execute(dict(meta, op="probe", revision="stale"), {})
    with pytest.raises(ValueError):
        peer.execute(dict(meta, op="confirm"), {})


def test_no_quorum_has_finite_deadline():
    t = table()
    hub = Hub(t)
    hub.nodes.pop(C)
    with pytest.raises(TimeoutError):
        asyncio.run(agree(hub, Offer(t, budget), wait=.01, progress=None))
