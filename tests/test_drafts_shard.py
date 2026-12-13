"""Local shard contract and optional, offline parity against the pinned Qwen3."""
import json
import os

import numpy as np
import pytest

from nexo.drafts import finetune, shard, weights


@pytest.mark.parametrize("index", [True, -1, 2, 0.0, "1"])
def test_frozen_requires_stage_zero_or_one(tmp_path, index):
    with pytest.raises(ValueError, match="Etapa"):
        shard.FrozenStage(tmp_path, index)


def test_no_missing_or_unverified_snapshots(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"invalid")
    for index in (0, 1):
        with pytest.raises(ValueError, match="revisión"):
            shard.FrozenStage(tmp_path, index)
    with pytest.raises(ValueError, match="revisión"):
        shard.load_tail(tmp_path)


def test_reject_invalid_wire_inputs_before_mlx(monkeypatch, tmp_path):
    monkeypatch.setattr(shard, "_load", lambda path, index: None)
    first, middle = (shard.FrozenStage(tmp_path, i) for i in (0, 1))
    for bad in (
        None, [[1]], np.array(2), np.zeros((1, 0), dtype=np.int32),
        np.zeros((2, 4), dtype=np.int32), np.zeros((1, 1, 1), dtype=np.int32),
        np.zeros((1, finetune.MAX_TOKENS + 1), dtype=np.int32),
        np.array([[7]], dtype=np.int64), np.array([[-1]], dtype=np.int32),
        np.array([[shard.VOCAB]], dtype=np.int32),
    ):
        with pytest.raises(ValueError):
            first(bad)
    for bad in (
        np.zeros((1, 1), dtype=np.float32), np.ones((1, 1, shard.WIDTH), dtype=np.float64),
        np.zeros((1, 1, shard.WIDTH - 1), dtype=np.float32),
        np.full((1, 1, shard.WIDTH), np.nan, dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            middle(bad)


@pytest.mark.skipif(os.getenv("NEXO_DRAFT_E2E") != "1", reason="requires local Qwen3 and MLX")
def test_real_three_shards_and_one_step_adapter_match_full_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_adapters, load_model

    mx.set_cache_limit(128 * 1024**2)
    tokens = np.arange(40, dtype=np.int32).reshape(1, -1)
    targets = [39, 151645]
    x = tokens
    for i in (0, 1):
        stage = shard.FrozenStage(weights.WEIGHTS, i)
        assert len(stage.model.layers) == 16
        assert list(stage.model.model.layers) == [str(n) for n in range(i * 16, i * 16 + 16)]
        assert hasattr(stage.model.model, "embed_tokens") == (i == 0)
        assert not hasattr(stage.model.model, "norm")
        assert not tree_flatten(stage.model.trainable_parameters())
        x = stage(x)
        assert x.dtype == np.float32 and x.shape == (1, 40, 2560)
        assert np.isfinite(x).all()
        del stage

    def logits(model, inputs):
        values = finetune._answer_logits(model, mx.array(inputs), mx.array([targets]))
        return np.array(values.astype(mx.float32))

    tail = shard.load_tail(weights.WEIGHTS)
    assert len(tail.layers) == finetune.LAYERS == 4
    before = logits(tail, x)
    finetune._train(tail, [(x, targets)], [(x, targets)], 1, tmp_path)
    after = logits(tail, x)
    assert np.isfinite(after).all() and not np.array_equal(before, after)
    assert set(mx.load(str(tmp_path / "adapters.safetensors"))) == {
        f"model.layers.{i}.{key}.{suffix}" for i in range(32, 36)
        for key in finetune.LORA["keys"] for suffix in ("lora_a", "lora_b")
    }
    del tail
    mx.clear_cache()
    full, _ = load_model(weights.WEIGHTS, trust_remote_code=False)
    np.testing.assert_array_equal(logits(full, tokens), before)
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": finetune.LAYERS, "lora_parameters": finetune.LORA,
    }))
    adapted = load_adapters(full, str(tmp_path))
    adapted.eval()
    np.testing.assert_array_equal(logits(adapted, tokens), after)
