"""Elastic barrier tests using the real selector, shuffle, codec and adapter writer."""
import asyncio
import hashlib
import json

import numpy as np
import pytest

from nexo.pipeline import checkpoint, engine, manifest, tasks
from nexo.pipeline.profile import MVP
from nexo.product import swarm_train as swarm

P, Q, R = "N-00000001", "N-00000002", "N-00000003"


def calibration(name):
    return dict(name=name, first_capacity=12, capacity=12, forward_ms=1, backward_ms=2,
                coordinator=name == "B", peak_mib=500, ram_mib=8000, protocol="nexo-wan-v2")


class Pool:
    transfer_bytes = 0
    die = False

    def __init__(self):
        self.measured = {P, Q}
        self.batches = []

    def available(self):
        return {n: (calibration(n), dict(rtt_ms=1, p95_ms=5, up_mbps=500, down_mbps=500, samples=5))
                for n in self.measured}

    def nodes(self):
        # R is connected but cannot participate until its measurement finishes.
        return {n: {"machine": n[-1] * 32} for n in self.measured | {R}}


@pytest.fixture
def pool(monkeypatch):
    task = tasks.Task(None, list(range(160)), list(range(40)), [], "a" * 64)
    monkeypatch.setattr(tasks, "load", lambda *_: task)
    monkeypatch.setattr(engine, "machine_id", lambda: "b" * 32)
    monkeypatch.setattr(manifest, "build", lambda cuts: dict(cuts=cuts, revision=MVP.revision))

    class CPU(swarm.Pipeline):
        async def __aenter__(self):
            self.manifest = manifest.build(self.cuts)
            self.base = checkpoint.fingerprint(self.manifest)
            if self.saved:
                assert self.saved.plan["run"] == self.run
                assert self.saved.plan["base"] == self.base
                assert self.saved.plan["cursor"] == self.step * 8
                assert self.saved.states[0]["b"][0] == self.step
            return self

        async def __aexit__(self, *args):
            pass

        async def train_step(self, rows):
            self.hub.batches.append(rows)
            self.step += 1
            return {"loss": np.array([1. / self.step], np.float32)}

        async def call(self, i, op, arrays, **kw):
            if op == "replica":
                if self.step == 2 and self.hub.die:
                    self.hub.die = False
                    self.hub.measured.remove(Q)
                    raise ConnectionError("Do not persist transport internals")
                return {"key": kw["key"]}, {}
            assert op == "snapshot"
            start, end = self.cuts[i:i+2]
            vec = np.arange(start * 8192, end * 8192, dtype=np.float32) + self.step
            state = dict(b=vec, m=-vec, v=vec, lr=np.array([manifest.RATE], np.float32),
                         step=np.array([self.step], np.int32), seed=np.array([manifest.SEED], np.int32))
            return {}, {"data": np.frombuffer(checkpoint.part(kw["plan"], i, state), np.uint8)}

    monkeypatch.setattr(swarm, "Pipeline", CPU)
    monkeypatch.setattr(swarm, "BundledPipeline", CPU)
    return Pool()


def test_lost_ack_and_early_new_arrival_resume_exactly(pool, tmp_path):
    pool.die = True
    seen = []

    async def hook(step):
        assert json.loads((tmp_path / "report.json").read_text())["steps"] == step
        seen.append(step)
        if step == 2:
            pool.measured.add(R)

    result = asyncio.run(swarm.train(pool, calibration("B"), tmp_path, quantum=4, min_peers=2,
                                    on_commit=hook, progress=None))
    assert seen == [1, 2, 3, 4]
    assert result["contributions"] == {P: 4, Q: 1, R: 2}
    assert result["mode"] == "physical_macs" and result["verified"]
    expected = np.random.default_rng(manifest.SEED).permutation(160)[:32].reshape(4, 8).tolist()
    assert pool.batches == [expected[i] for i in (0, 1, 1, 2, 3)]
    assert [e["step"] for e in result["events"] if e["event"] == "recovery"] == [1]
    assert [e["step"] for e in result["events"] if e["event"] == "repartition"] == [1, 2]
    assert len(list((tmp_path / "pipeline/checkpoints").glob("*.nexo"))) == 4
    assert json.loads((tmp_path / "report.json").read_text()) == result
    assert "transport internals" not in json.dumps(result)
    assert result["adapter_sha256"] == hashlib.sha256((tmp_path / "adapter.safetensors").read_bytes()).hexdigest()
    ref = asyncio.run(swarm.train(Pool(), calibration("B"), tmp_path / "ref", progress=None))
    assert ref["state_sha256"] == result["state_sha256"] and ref["losses"] == result["losses"]


def test_quantum_uses_waiting_worker_after_barrier(pool, tmp_path):
    pool.measured.add(R)
    result = asyncio.run(swarm.train(pool, calibration("B"), tmp_path, steps=2, quantum=1, progress=None))
    assert sorted(result["contributions"].values()) == [1, 1, 2]
    assert len(pool.batches) == 2


def test_too_few_measured_workers_never_starts(pool, tmp_path):
    with pytest.raises(TimeoutError):
        asyncio.run(swarm.train(pool, calibration("B"), tmp_path, min_peers=3, wait=.05, progress=None))
    assert not pool.batches
    assert not (tmp_path / "adapter.safetensors").exists()


def test_refuse_mismatched_mode(pool, tmp_path):
    with pytest.raises(RuntimeError, match="placement"):
        asyncio.run(swarm.train(pool, calibration("B"), tmp_path, demo=True, progress=None))
    assert not pool.batches


@pytest.mark.parametrize("kwargs", [{"steps": 21}, {"steps": True}, {"quantum": 0},
                                    {"wait": float("nan")}, {"min_peers": 0}])
def test_bad_budget(pool, tmp_path, kwargs):
    with pytest.raises(ValueError):
        asyncio.run(swarm.train(pool, calibration("B"), tmp_path, **kwargs))
    assert not list(tmp_path.iterdir())
