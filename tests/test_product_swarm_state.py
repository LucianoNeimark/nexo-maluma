"""CPU-only checkpoint migration tests with a deterministic local inventory stub."""
import hashlib
from dataclasses import replace

import numpy as np
import pytest
from safetensors import safe_open

from nexo.pipeline import checkpoint, manifest
from nexo.pipeline.profile import MVP
from nexo.product import swarm_state as swarm


def _inventory(cuts):
    return {"revision": MVP.revision, "cuts": list(cuts), "schema": "nexo.split.v1"}


@pytest.fixture
def saved(monkeypatch):
    monkeypatch.setattr(manifest, "build", _inventory)
    cuts = [0, 12, 24]
    base = _inventory(cuts)
    rng = np.random.default_rng(2026)
    plan = dict(cuts=cuts, base=checkpoint.fingerprint(base), step=23, rows=160, cursor=24,
                round=1, rounds=3, loss=1.2, run="a"*32, attempt="b"*32, task_id=None,
                digest="d"*64, rng=rng.bit_generator.state)
    parts = []
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        values = np.arange(start * MVP.adapter_per_layer, end * MVP.adapter_per_layer, dtype=np.float32)
        state = dict(b=values, m=-values, v=values + 3,
                     lr=np.array([manifest.RATE], np.float32), step=np.array([23], np.int32),
                     seed=np.array([manifest.SEED], np.int32))
        parts.append(checkpoint.part(plan, i, state))
    body = checkpoint.assemble(plan, base, [{"correct": 12, "total": 40}], parts)
    return checkpoint.decode(body, checkpoint.sha(body))


@pytest.mark.parametrize("cuts", [[0, 6, 12, 18, 24], [0, 1, 3, 6, 9, 12, 15, 19, 23, 24]])
def test_dynamic_migration_and_wire_identity(saved, cuts):
    from nexo.pipeline.transport import identity

    moved = swarm.repartition(saved, cuts)
    assert swarm.state_digest(moved) == swarm.state_digest(saved)
    assert swarm.repartition(moved, saved.plan["cuts"]).key == saved.key
    meta = dict(run="b"*32, attempt="c"*32, op="init", step=23, stage=len(cuts)-2)
    assert identity(meta) == meta
    for bad in [9, -1, True, 1.5]:
        with pytest.raises(ValueError):
            identity(dict(meta, stage=bad))


def test_reshard_two_three_two_exactly(saved, monkeypatch):
    def forbidden(*args):
        pytest.fail("Repartition must not save or publish any checkpoints")

    monkeypatch.setattr(checkpoint, "save", forbidden)
    cuts = [0, 5, 17, 24]
    moved = swarm.repartition(saved, cuts)
    assert moved.plan == dict(saved.plan, cuts=cuts, base=checkpoint.fingerprint(_inventory(cuts)))
    assert saved.plan["cuts"] == [0, 12, 24]
    assert moved.history == saved.history and moved.history is not saved.history
    assert moved.key != saved.key and moved.summary()["resumable"]
    assert swarm.state_digest(saved) == swarm.state_digest(moved)
    for i, state in enumerate(moved.states):
        expected = np.arange(cuts[i] * 8192, cuts[i + 1] * 8192, dtype=np.float32)
        for name, values in (("b", expected), ("m", -expected), ("v", expected + 3)):
            np.testing.assert_array_equal(state[name], values)
        for name in ("lr", "seed", "step"):
            np.testing.assert_array_equal(state[name], saved.states[0][name])
    restored = swarm.repartition(moved, [0, 12, 24])
    assert restored.key == saved.key
    assert swarm.state_digest(swarm.repartition(moved, [0, 24])) == swarm.state_digest(saved)


@pytest.mark.parametrize("cuts", [[], [0, 24, 24], [1, 24], [0, True, 24], list(range(10)) + [24],
                                  [0, 14, 31, 48], [0, 18, 6, 24], (0, 24)])
def test_unsupported_cuts(saved, cuts):
    with pytest.raises(ValueError):
        swarm.repartition(saved, cuts)


@pytest.mark.parametrize("field", ["b", "m", "v"])
def test_any_changed_vector_changes_digest_and_invalidates_commit(saved, field, tmp_path):
    before = swarm.state_digest(saved)
    saved.states[1][field] = saved.states[1][field].copy()
    saved.states[1][field][-1] += 1
    assert swarm.state_digest(saved) != before
    with pytest.raises(ValueError):
        swarm.repartition(saved, [0, 24])
    with pytest.raises(ValueError):
        swarm.export_adapter(saved, tmp_path / "wrong.safetensors")
    assert not list(tmp_path.iterdir())


def test_reject_bad_source_or_inconsistent_scalar(saved):
    with pytest.raises(ValueError):
        swarm.repartition(replace(saved, key="0"*64), [0, 24])
    with pytest.raises(ValueError):
        swarm.repartition(replace(saved, plan=dict(saved.plan, base="x"*64)), [0, 24])
    saved.states[1]["step"] = np.array([21], np.int32)
    with pytest.raises(ValueError):
        swarm.state_digest(saved)


def test_export_exact_b_only_no_checkpoint_or_training_data(saved, tmp_path):
    path = tmp_path / "adapter.safetensors"
    checksum = swarm.export_adapter(swarm.repartition(saved, [0, 3, 11, 24]), path)
    assert checksum == hashlib.sha256(path.read_bytes()).hexdigest()
    with safe_open(str(path), framework="numpy") as store:
        assert store.metadata()["schema"] == "nexo.swarm.lora-b.v1"
        assert store.metadata()["revision"] == MVP.revision
        assert len(store.keys()) == 48
        for layer in range(24):
            prefix = f"model.layers.{layer}.self_attn."
            q, v = (store.get_tensor(prefix + name + ".lora_b") for name in ("q_proj", "v_proj"))
            assert q.shape == (8, 896) and v.shape == (8, 128)
            expected = np.arange(layer * 8192, (layer + 1) * 8192, dtype=np.float32)
            np.testing.assert_array_equal(np.concatenate([q.ravel(), v.ravel()]), expected)
    assert saved.plan["run"].encode() not in path.read_bytes()
    with pytest.raises(FileExistsError):
        swarm.export_adapter(saved, path)
    assert list(tmp_path.iterdir()) == [path] and checksum == hashlib.sha256(path.read_bytes()).hexdigest()
