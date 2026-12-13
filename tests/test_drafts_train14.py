"""Offline tests with the tiny, synthetic BF16 shards and CPU fixture."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import numpy as np
import pytest

from nexo.drafts import shard14, train14
from nexo.pipeline.large import QWEN14
from test_drafts_shard14 import mini

ROWS = [(np.zeros((1, 2, 5120), np.float32), [0, 152063])]
GIB = 1 << 30


@pytest.mark.parametrize("steps,budget", [
    (True, GIB), (0, GIB), (65, GIB), (1.0, GIB), (1, True), (1, 0), (64, 2.0),
])
def test_invalid_limits_before_io(steps, budget, tmp_path, monkeypatch):
    monkeypatch.setattr(shard14, "stage_bytes", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError):
        train14.tune(ROWS, ROWS, steps, tmp_path / "new", budget)


@pytest.mark.parametrize("rows", [
    [], [None], [(np.zeros((1, 2, 5120), np.float64), [1])], [(np.ones((1, 5120), np.float32), [1])],
    [(np.zeros((2, 1, 5120), np.float32), [1])], [(np.zeros((1, 385, 5120), np.float32), [1])],
    [(np.zeros((1, 1, 5119), np.float32), [1])], [(np.full((1, 2, 5120), np.nan, np.float32), [1])],
    *[[(ROWS[0][0], labels)] for labels in ([], [1, 2, 3], [True], [1.0], [-1], [152064], "1")],
])
def test_bad_examples_before_weights(rows, tmp_path, monkeypatch):
    monkeypatch.setattr(shard14, "stage_bytes", Mock(side_effect=AssertionError))
    for train, valid in ((rows, ROWS), (ROWS, rows)):
        with pytest.raises(ValueError):
            train14.tune(train, valid, 1, tmp_path / "new", 16 * GIB)


@pytest.mark.parametrize("limit", ["requested", "memory_size", "max_recommended_working_set_size", "mlx"])
def test_preflight_reserves_one_gib_before_loading(limit, tmp_path, monkeypatch):
    import mlx.core as mx

    size = 9 * GIB
    caps = dict(memory_size=16 * GIB, max_recommended_working_set_size=13 * GIB,
                requested=12 * GIB, mlx=11 * GIB)
    caps[limit] = size + GIB - 1
    monkeypatch.setattr(mx, "device_info", lambda: caps)
    monkeypatch.setattr(mx, "get_memory_limit", lambda: caps["mlx"])
    monkeypatch.setattr(shard14, "stage_bytes", Mock(return_value=size))
    monkeypatch.setattr(shard14, "load_stage", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="10240 MiB"):
        train14.tune(ROWS, ROWS, 1, tmp_path / "new", caps["requested"])
    shard14.stage_bytes.assert_called_once_with(shard14.WEIGHTS, 2)
    assert not list(tmp_path.iterdir())


def test_only_reply_positions_are_projected():
    import mlx.core as mx

    with mx.stream(mx.cpu):
        head = Mock(side_effect=lambda x: x)
        model = SimpleNamespace(model=lambda x: x, lm_head=head)
        x = mx.arange(15).reshape(1, 5, 3).astype(mx.bfloat16)
        loss = train14._loss(model, x, mx.array([[0, 1]]))
        assert np.isfinite(loss.item())
        assert head.call_args.args[0].tolist() == [[[9, 10, 11], [12, 13, 14]]]


@pytest.fixture
def batches(mini, monkeypatch, tmp_path):
    import mlx.core as mx

    monkeypatch.setattr(shard14, "WEIGHTS", tmp_path)
    monkeypatch.setattr(mx, "device_info", lambda: dict(memory_size=8 * GIB,
                                                      max_recommended_working_set_size=2 * GIB))
    tokens = [np.array([[2, 7, 4, 6, 3]], np.int32), np.array([[4, 1, 8]], np.int32)]
    a, b = (shard14.FrozenStage(tmp_path, i) for i in (0, 1))
    rows = [(b(a(ids)), labels) for ids, labels in zip(tokens, ([6, 3, 47], [47]))]
    return tokens, rows


def test_cpu_adapter_reloads_and_matches_token_weighted_validation(mini, batches, tmp_path, monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tuner.utils import load_adapters

    tokens, rows = batches
    output = tmp_path / "new"
    references, events = [], []
    load = shard14.load_stage

    def track(path, index):
        assert path == tmp_path and index == 2
        stage = load(path, index)
        references.append(weakref.ref(stage))
        return stage

    def reference_loss():
        mini.eval()
        total = 0
        for ids, (_, labels) in zip(tokens, rows):
            logits = mini(mx.array(ids))[:, -len(labels):].astype(mx.float32)
            total += nn.losses.cross_entropy(logits, mx.array([labels])).sum().item()
        return total / 4

    monkeypatch.setattr(shard14, "load_stage", track)
    old_limit = mx.get_memory_limit()
    before = reference_loss()
    result = train14.tune(rows, rows, 3, output, 4 * GIB, events.append)
    assert len(references) == 1 and references[0]() is None
    assert events == [1, 2, 3]
    assert mx.get_memory_limit() == old_limit
    assert result["budget_bytes"] == 2 * GIB and result["reserve_bytes"] == GIB
    assert result["weights_bytes"] == shard14.stage_bytes(tmp_path, 2)
    assert 0 < result["active_bytes"] <= result["peak_bytes"] <= result["budget_bytes"]
    assert result["before"] == pytest.approx(before)
    assert 0 < result["changed_tensors"] <= 16
    assert output.stat().st_mode & 0o077 == 0
    assert {p.name for p in output.iterdir()} == {"manifest.json", "adapters.safetensors", "adapter_config.json"}
    manifest = train14.verify_checkpoint(output, result["manifest_sha256"])
    assert manifest["revision"] == QWEN14["revision"] and manifest["model"] == QWEN14["model"]
    assert manifest["steps"] == 3
    config = json.loads((output / "adapter_config.json").read_text())
    assert config["model"] == QWEN14["model"] and config["revision"] == QWEN14["revision"]
    assert config["num_layers"] == 4 and config["mask_prompt"]
    adapter = output / "adapters.safetensors"
    assert hashlib.sha256(adapter.read_bytes()).hexdigest() == result["adapter_sha256"]
    params = mx.load(adapter)
    assert set(params) == {
        f"model.layers.{i}.self_attn.{key}_proj.lora_{leaf}"
        for i in range(44, 48) for key in ("q", "v") for leaf in ("a", "b")
    }
    assert any(mx.any(value != 0).item() for key, value in params.items() if key.endswith("lora_b"))
    load_adapters(mini, str(output))
    assert result["after"] == pytest.approx(reference_loss())
    with pytest.raises(ValueError, match="existe"):
        train14.tune(rows, rows, 3, output, 4 * GIB)
    for file in output.iterdir():
        raw = file.read_bytes()
        file.write_bytes(raw + b" ")
        with pytest.raises(ValueError):
            train14.verify_checkpoint(output, result["manifest_sha256"])
        file.write_bytes(raw)


@pytest.mark.parametrize("failure", ["load", "training", "no_update", "nonfinite"])
def test_failure_does_not_publish_or_leave_lower_memory_limit(batches, tmp_path, monkeypatch, failure):
    import mlx.core as mx
    import mlx.optimizers as optim

    _, rows = batches
    output = tmp_path / "new"
    old_limit = mx.get_memory_limit()
    originals = set(tmp_path.iterdir())
    events = []
    if failure in ("load", "training"):
        peak = mx.get_peak_memory
        monkeypatch.setattr(mx, "get_peak_memory",
                            lambda: 2 * GIB + 1 if failure == "load" or events else peak())
        error = MemoryError
    elif failure == "no_update":
        monkeypatch.setattr(optim.Adam, "update", lambda *args: None)
        error = RuntimeError
    else:
        monkeypatch.setattr(train14, "_loss", lambda *args: mx.array(float("nan")))
        error = FloatingPointError
    with pytest.raises(error):
        train14.tune(rows, rows, 2, output, 4 * GIB, events.append)
    assert mx.get_memory_limit() == old_limit
    assert set(tmp_path.iterdir()) == originals
    if failure == "training":
        assert events == [1]
