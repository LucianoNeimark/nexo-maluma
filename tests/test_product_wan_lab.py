"""Session tests with synthetic links. No GPU, network or physical addresses."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from examples.product import lab
from nexo.product import wan_lab as session


def node(name, cap=24):
    return dict(name=name, capacity=cap, first_capacity=cap, forward_ms=1, backward_ms=2,
                coordinator=name == "B", peak_mib=600., ram_mib=16384., protocol="nexo-wan-v1")


def link(delay=1):
    return dict(rtt_ms=delay, p95_ms=delay, up_mbps=1000, down_mbps=1000, samples=5)


def test_all_or_auto_excludes_a_slow_worker():
    nodes = {n: node(n) for n in "ABC"}
    links = {"A": link(), "C": link(120)}
    both, details = session.rank(nodes, links, 2, False)
    all_nodes, _ = session.rank(nodes, links, 2, True)
    assert details["candidates"] == 553
    assert both.stages == ("A", "B") and len(all_nodes.stages) == 3
    assert both.ms < all_nodes.ms
    assert session.rank(nodes, dict(A=link(120), C=link(120)), 2, False)[0].stages == ("B",)


def test_unknown_links_and_impossible_budgets_stop_placement():
    with pytest.raises(ValueError):
        session.rank({"A": node("A"), "B": node("B")}, {}, 2, True)
    with pytest.raises(RuntimeError):
        session.rank({"A": node("A", 8), "B": node("B", 8)}, {"A": link()}, 2, True)


@pytest.mark.parametrize("change", [dict(protocol="other"), dict(name="B"), dict(coordinator=True),
                                    dict(forward_ms=float("nan")), dict(peak_mib=20000)])
def test_does_not_accept_incompatible_measurements(change):
    with pytest.raises(ValueError):
        session.rank({"A": {**node("A"), **change}, "B": node("B")}, {"A": link()}, 2, True)


def test_worker_checks_layer_budget_before_loading(tmp_path):
    worker = session.Participant(node("C", 8), tmp_path)
    for cuts, index in [([0, 8, 15, 24], 2), ([0, 8, 16, 24], 1), ([0, 14, 31, 48], 2)]:
        with pytest.raises(ValueError):
            worker.execute(dict(op="init", cuts=cuts, stage=index), {})
    assert worker.stage.model is None
    assert worker.execute(dict(op="finish"), {})[0] == {"finished": True}
    with pytest.raises(ValueError):
        worker.execute(dict(op="finish"), {})


def test_pin_rejects_wrong_mode_and_changed_session(monkeypatch):
    hub = session.LabHub("test", ["A"])
    hub._peers["A"] = SimpleNamespace(machine="a"*32, session="b"*32)
    monkeypatch.setattr(hub, "nodes", lambda: {"A": {"machine": "a"*32}})
    monkeypatch.setattr(session, "mode", lambda *args: "local_processes")
    with pytest.raises(RuntimeError):
        hub.pin(False)
    hub.pin(True)
    with pytest.raises(ValueError):
        asyncio.run(hub._route(dict(name="A", machine="a"*32, session="c"*32), {}))
    with pytest.raises(ValueError):
        asyncio.run(hub._route({"name": "C"}, {}))


def test_one_stage_does_not_claim_distributed_parity(monkeypatch, tmp_path):
    async def sample(*args):
        return node("A"), link(120)

    async def fit(plan, hub, root, steps, *, baseline, progress):
        assert (root / "plan.json").exists()
        assert not baseline and plan.stages == ("B",)
        return {"parity": None}

    hub = SimpleNamespace(workers=("A",), pin=lambda _: "physical_macs", delay_s=0)
    monkeypatch.setattr(session, "measure", sample)
    monkeypatch.setattr(session, "fit", fit)
    result = asyncio.run(session.coordinate(hub, node("B"), tmp_path, demo=False, steps=2,
                         use_all=False, compare=True, samples=5, profile_only=False,
                         progress=lambda _: None))
    assert result["training"]["parity"] is None
    assert json.loads((tmp_path / "plan.json").read_text())["training"] is None


def test_fail_closed_on_route_outside_tailscale(monkeypatch):
    sample = {"BackendState": "Running", "Self": {"Online": True, "TailscaleIPs": ["100.64.0.2"]},
              "Peer": {"fake": {"Online": True, "TailscaleIPs": ["100.64.0.3"]}}}

    def check(cmd, **kwargs):
        if cmd[0] == "/sbin/route":
            return "interface: en0\n"
        return json.dumps(sample)

    monkeypatch.setattr(lab.subprocess, "check_output", check)
    assert lab.tailnet_host() == "100.64.0.2"
    for address in ("100.64.0.2", "100.64.0.3", "100.64.0.4", "192.0.2.1", "127.0.0.1"):
        with pytest.raises(RuntimeError):
            lab.tailnet_host(address)
    sample["BackendState"] = "Stopped"
    with pytest.raises(RuntimeError):
        lab.tailnet_host()


def test_local_defaults_and_capped_reference():
    args = lab.arguments(["demo"])
    assert args.compare and not args.auto and args.steps == 2 and args.rtt_ms == 0
    with pytest.raises(SystemExit):
        lab.arguments(["demo", "--max-layers", "8"])
    assert not lab.arguments(["host", "--max-layers", "8"]).compare
    with pytest.raises(SystemExit):
        lab.arguments(["host", "--rtt-ms", "100"])
