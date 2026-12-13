"""Transport selection, per-run accounting and fair paired runs without MLX."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from examples.product.lab import arguments
from nexo.pipeline.transport import Hub
from nexo.product import wan_fit
from nexo.product.wan_lab import LabHub, rank


def group(rtt=120):
    profiles = {k: dict(name=k, first_capacity=8, capacity=8, forward_ms=1.5, backward_ms=4.,
                        coordinator=k == "B", peak_mib=450, ram_mib=16384, protocol="nexo-wan-v2")
                for k in "ABC"}
    links = {k: dict(rtt_ms=delay, up_mbps=400, down_mbps=400)
             for k, delay in (("A", 1), ("C", rtt))}
    return profiles, links


def test_one_required_remote_worker_changes_schedule_not_capacity():
    quick, forecast = rank(*group(1), 2, True)
    distant, slower = rank(*group(120), 2, True)
    assert quick.cuts == distant.cuts == (0, 8, 16, 24)
    assert forecast["transport"] == "standard"
    assert slower["transport"] == "bundled"
    assert distant.stages == ("A", "B", "C")  # replica stays near B
    assert forecast["candidates"] == slower["candidates"] == 2
    assert rank(*group(), 2, True, "standard")[0].ms > distant.ms
    assert rank(*group(1), 2, True, "bundled")[0].ms > quick.ms


def test_v1_peer_never_receives_an_unsupported_operation():
    nodes, links = group()
    nodes["C"]["protocol"] = "nexo-wan-v1"
    assert rank(nodes, links, 2, True)[1]["transport"] == "standard"
    with pytest.raises(ValueError, match="updated workers"):
        rank(nodes, links, 2, True, "bundled")
    with pytest.raises(ValueError, match="Unknown"):
        rank(nodes, links, 2, True, "custom")


def test_training_rpc_counts_exclude_validation_setup_and_probes(monkeypatch):
    async def reply(*args, **kwargs):
        return {}, {}

    monkeypatch.setattr(Hub, "call", reply)
    hub = LabHub("unused", ["A", "C"])

    async def trial():
        for op in ("probe", "init", "bundle_tail", "update", "snapshot", "close"):
            await hub.call("C", dict(run="left", op=op), {})
        for train in (False, True):
            await hub.call("A", dict(run="right", op="forward", train=train), {})

    asyncio.run(trial())
    assert hub.training_calls == {
        "left": {"C": {"bundle_tail": 1, "update": 1, "snapshot": 1}},
        "right": {"A": {"forward": 1}},
    }


@pytest.mark.parametrize("bundled", (True, False))
def test_pair_keeps_layout_and_compares_final_state_and_losses(monkeypatch, tmp_path, bundled):
    chosen, _ = rank(*group(), 2, True)
    calls = []
    data = SimpleNamespace(train=range(160))
    monkeypatch.setattr(wan_fit.tasks, "load", lambda *args: data)

    async def simulate(stages, cuts, hub, root, task, steps, progress, *, bundled=False):
        calls.append((stages, cuts, task, steps, bundled))
        state = dict.fromkeys(("b", "m", "v"), np.array([0.], dtype=np.float32))
        if bundled:
            state["m"] = np.array([.25], dtype=np.float32)
        stats = dict(transport="bundled" if bundled else "standard", train_s=2. if bundled else 5.,
                     commit_s=1., remote_calls=16 if bundled else 42, losses=[1., .5])
        return stats, SimpleNamespace(states=[state])

    monkeypatch.setattr(wan_fit, "_run", simulate)
    run = asyncio.run(wan_fit.fit(chosen, object(), tmp_path, 2, benchmark=True, bundled=bundled))
    assert calls == [(chosen.stages, list(chosen.cuts), data, 2, flag) for flag in (not bundled, bundled)]
    compare = run["benchmark"]
    assert compare["speedup"] == 2
    assert compare["standard_calls"] == 42 and compare["bundled_calls"] == 16
    assert compare["parity"]["max_abs"]["m"] == .25
    assert not compare["parity"]["exact"] and run["parity"] is None


def test_benchmark_always_trains_all_workers():
    for option in ("--auto", "--profile-only"):
        with pytest.raises(SystemExit):
            arguments(["demo", "--benchmark", option])
    args = arguments(["host", "--max-layers", "8", "--benchmark"])
    assert args.benchmark and not args.compare
