from scripts.split_benchmark import rebalance
from nexo.pipeline import engine


def test_rebalance_uses_observed_cost_and_resident_memory():
    manifest = {"tensors": {"model.layers.0.weight": {"bytes": 8 * 2**20}}}
    rows = [dict(compute_s=1., peak_mib=200., mlx_mib=180., to=i*8+7, **{"from": i*8})
            for i in range(3)]
    assert rebalance(rows, manifest) == [0, 8, 16, 24]
    rows[0]["peak_mib"] = 320.
    assert rebalance(rows, manifest)[1] < 8
    rows[0]["peak_mib"] = 200.
    rows[2]["compute_s"] = 2.
    assert rebalance(rows, manifest)[2] > 16


def test_verified_mode_and_central_stage(monkeypatch):
    monkeypatch.setenv("NEXO_SPLIT_NODES", "A,local,C")
    monkeypatch.delenv("NEXO_SPLIT_CUTS", raising=False)
    nodes, cuts = engine.topology()
    assert cuts == [0, 8, 16, 24] and nodes == ["A", None, "C"]
    monkeypatch.setattr(engine, "machine_id", lambda: "1" * 32)
    assert engine.mode(nodes, {}) is None
    peers = {"A": {"machine": "2" * 32}, "C": {"machine": "3" * 32}}
    assert engine.mode(nodes, peers) == "physical_macs"
    peers["A"]["machine"] = "1" * 32
    assert engine.mode(nodes, peers) is None
    peers["C"]["machine"] = "1" * 32
    assert engine.mode(nodes, peers) == "local_processes"
