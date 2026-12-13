"""CPU-only tests. Simulate compute, keep the real shuffle and checkpoint codec."""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from nexo.pipeline import checkpoint, engine, tasks
from nexo.pipeline.manifest import RATE, SEED
from nexo.pipeline.profile import MVP
from nexo.product import wan_fit
from nexo.product.wan import Estimate


PLAN = Estimate(1, ("C", "B", "A"), (0, 5, 16, 24), 0, 0, 0)


@pytest.fixture
def cpu(monkeypatch, tmp_path):
    # Keep the real loader and digest without depending on the checkout corpus.
    data = tmp_path / "data"
    data.mkdir()
    for split, count in (("train", 160), ("eval", 40)):
        rows = [json.dumps({"text": f"{split}-{i}", "label": "pagos"}) for i in range(count)]
        (data / f"{split}.jsonl").write_text("\n".join(rows), encoding="utf-8")
    monkeypatch.setattr(tasks, "ROOT", tmp_path)
    batches = []
    hub = SimpleNamespace(transfer_bytes=97,
                          nodes=lambda: {"A": {"machine": "a" * 32}, "C": {"machine": "c" * 32}})
    monkeypatch.setattr(engine, "machine_id", lambda: "b" * 32)

    class Dummy(wan_fit.Pipeline):
        async def __aenter__(self):
            self.manifest = dict(cuts=self.cuts, revision=MVP.revision)
            self.base = checkpoint.fingerprint(self.manifest)
            if self.hub:
                self.hub.transfer_bytes += 23  # setup is excluded
            return self

        async def __aexit__(self, *args):
            pass

        async def train_step(self, rows):
            batches.append(rows)
            self.step += 1
            self.tokens += 12
            self.local[self.size // 2].bytes += 19
            if self.hub:
                self.hub.transfer_bytes += 47
            return {"loss": np.array([1 / self.step], np.float32)}

        async def call(self, i, op, arrays, **kw):
            if op == "replica":
                return {"key": kw["key"]}, {}
            assert op == "snapshot"
            start, end = self.cuts[i:i + 2]
            vec = np.arange(start * MVP.adapter_per_layer, end * MVP.adapter_per_layer, dtype=np.float32)
            state = dict(b=vec, m=vec, v=vec, seed=np.array([SEED], np.int32),
                         step=np.array([self.step], np.int32), lr=np.array([RATE], np.float32))
            return {}, {"data": np.frombuffer(checkpoint.part(kw["plan"], i, state), np.uint8)}

    monkeypatch.setattr(wan_fit, "Pipeline", Dummy)
    return hub, batches


def test_trial_matches_single_stage_and_engine_can_resume(cpu, tmp_path, monkeypatch):
    hub, batches = cpu
    messages = []
    report = asyncio.run(wan_fit.fit(PLAN, hub, tmp_path, 2, baseline=True, progress=messages.append))
    json.dumps(report, allow_nan=False)
    assert len(messages) == 4 and report["verified"] and report["resumable"]
    assert report["parity"] == dict(exact=True, elements=196608, max_abs=dict(loss=0, b=0, m=0, v=0))
    assert report["mode"] == "physical_macs" and report["stages"] == ["C", "B", "A"]
    assert report["remote_bytes"] == 94 and report["ipc_bytes"] == 38
    assert report["baseline"]["remote_bytes"] == 0
    assert report["eval"] is None and report["losses"] == [1., .5]
    assert batches[:2] == batches[2:]
    monkeypatch.delenv("NEXO_SPLIT_14B", raising=False)
    monkeypatch.setenv("NEXO_SPLIT_NODES", "C,local,A")
    monkeypatch.setenv("NEXO_SPLIT_CUTS", "0,5,16,24")
    resumed = engine.Engine(tmp_path / "planned", hub)
    resumed.resume(report["checkpoint"])
    p = resumed.saved.plan
    assert p["cursor"] == 16 and p["round"] == 0 and resumed.rounds == 1
    rng = np.random.default_rng()
    rng.bit_generator.state = p["rng"]
    expected = [resumed.data.train[i] for i in rng.permutation(160)[:16]]
    assert batches[0] + batches[1] == expected
    with pytest.raises(FileExistsError):
        asyncio.run(wan_fit.fit(PLAN, hub, tmp_path, 1))


def test_full_epoch_has_eval_without_claiming_parity(cpu, tmp_path, monkeypatch):
    async def evaluate(pipe, rows):
        assert pipe.step == 20 and rows == tasks.load(tmp_path, None).eval
        return dict(total=len(rows), correct=12, accuracy=.3, loss=1.2)

    monkeypatch.setattr(wan_fit, "evaluate", evaluate)
    plan = Estimate(1, ("B",), (0, 24), 0, 0, 0)
    report = asyncio.run(wan_fit.fit(plan, None, tmp_path, 20))
    assert report["parity"] is report["baseline"] is None
    assert report["mode"] == "local_processes" and not report["resumable"]
    assert report["eval"]["total"] == 40 and report["eval"]["step"] == 20
    saved = checkpoint.load(tmp_path / "planned/pipeline/checkpoints", report["checkpoint"])
    assert saved.plan["cursor"] == 0 and saved.history == [report["eval"]]


def test_different_optimizer_or_loss_fails_exact_parity():
    zero = dict.fromkeys(("b", "m", "v"), np.array([0], np.float32))
    ref = SimpleNamespace(states=[zero])
    observed = SimpleNamespace(states=[dict(zero, v=np.array([.25], np.float32))])
    check = wan_fit._parity(observed, ref, [.5, 1.], [.25, 1.])
    assert not check["exact"]
    assert check["max_abs"] == dict(b=0, m=0, v=.25, loss=.25)


@pytest.mark.parametrize("steps", [0, 21, True, 1.5])
def test_invalid_length_has_no_side_effects(tmp_path, steps):
    with pytest.raises(ValueError):
        asyncio.run(wan_fit.fit(PLAN, None, tmp_path, steps))
    assert not list(tmp_path.iterdir())


def test_missing_nodes_cannot_fall_back_silently(cpu, tmp_path):
    with pytest.raises(RuntimeError, match="Missing worker"):
        asyncio.run(wan_fit.fit(PLAN, None, tmp_path, 1))
