import os

import numpy as np
import pytest

from nexo.pipeline import checkpoint as ck
from nexo.pipeline.manifest import RATE, SEED
from nexo.pipeline.runtime import Handler, validate_batch
from nexo.weights import REVISION


def sample(step=1, wrong_part=False):
    cuts = [0, 8, 16, 24]
    manifest = dict(revision=REVISION, cuts=cuts)
    plan = dict(run="1"*32, attempt="2"*32, cuts=cuts, base=ck.fingerprint(manifest),
                step=step, round=0, rounds=1, cursor=8*step, rows=32,
                rng=np.random.default_rng(SEED).bit_generator.state)
    parts = []
    for stage in range(3):
        state = {k: np.zeros(8192 * 8, np.float32) for k in ("b", "m", "v")}
        state.update(seed=np.array([SEED], np.int32), step=np.array([step], np.int32),
                     lr=np.array([RATE], np.float32))
        p = plan | {"attempt": "3"*32} if wrong_part and stage == 1 else plan
        parts.append(ck.part(p, stage, state))
    return ck.assemble(plan, manifest, [], parts)


def test_atomic_checkpoint(tmp_path, monkeypatch):
    good = sample()
    key = ck.save(tmp_path, good, ck.sha(good))
    for bad in (sample(wrong_part=True), good[:-1], good[:-10] + b"x" * 10):
        with pytest.raises(ValueError):
            ck.save(tmp_path, bad, ck.sha(bad))
    new = sample(step=2)
    with monkeypatch.context() as m:
        def power_loss(*_):
            raise OSError("disco")
        m.setattr(os, "replace", power_loss)
        with pytest.raises(OSError):
            ck.save(tmp_path, new, ck.sha(new))
    (tmp_path / "incomplete.pending").write_bytes(new[:300])
    (tmp_path / (ck.sha(new) + ".nexo")).write_bytes(new[:300])
    assert ck.latest(tmp_path).key == key
    assert ck.latest(tmp_path, cuts=[0, 12, 24]) is None
    assert ck.latest(tmp_path, cuts=[0, 8, 16, 24]).key == key
    with pytest.raises(ValueError):
        ck.load(tmp_path, "../" + key)
    with pytest.raises(ValueError):
        ck.save(tmp_path, new, ck.sha(new), ("1"*32, "2"*32, 1), 1)


def test_stale_attempt_and_tensor_dimensions(tmp_path):
    handler = Handler(tmp_path)
    handler.owner, handler.model, handler.step = ("1"*32, "2"*32, 0), object(), 1
    msg = dict(run="1"*32, attempt="2"*32, stage=0, step=1, op="backward", micro=0)
    for edit in ({"step": 0}, {"attempt": "a"*32}, {"stage": 1}, {"run": "3"*32}, {}):
        with pytest.raises(ValueError):
            handler._execute(msg | edit, {})
    targets = np.array([0], np.int32)
    for x in (np.zeros((1, 1, 895), np.float32), np.zeros((1, 1, 896), np.int32),
              np.zeros((1, 1537, 896), np.float32)):
        with pytest.raises(ValueError):
            validate_batch(1, x, targets, targets)
