"""Tiny BF16 Qwen2 blocks exercise the 48-layer path without external weights."""
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def mini(monkeypatch):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock

    config = dict(model_type="qwen2", num_hidden_layers=48, hidden_size=128,
                  intermediate_size=192, num_attention_heads=2, num_key_value_heads=1,
                  vocab_size=256, rms_norm_eps=1e-6, tie_word_embeddings=False)
    block = TransformerBlock(ModelArgs.from_dict(config))
    shapes = {k: a.shape for k, a in tree_flatten(block.parameters())}
    requests = []
    rng = np.random.default_rng(71)

    def random(shape):
        return mx.array(rng.normal(0., .02, shape), dtype=mx.bfloat16)

    tensors = {"model.embed_tokens.weight": random((256, 128)),
               "lm_head.weight": random((4, 128)),
               "model.norm.weight": mx.ones((128,), dtype=mx.bfloat16)}
    for i in range(48):
        for name, shape in shapes.items():
            value = mx.ones(shape, dtype=mx.bfloat16) if "norm" in name else random(shape)
            tensors[f"model.layers.{i}.{name}"] = value

    def build(cuts):
        def owner(name):
            if name.startswith("model.embed_tokens."):
                return 0
            if name.startswith("model.layers."):
                layer = int(name.split(".")[2])
                return next(j for j, end in enumerate(cuts[1:]) if layer < end)
            return len(cuts) - 2

        return {"config": config, "quantization": None,
                "tensors": {k: {"stage": owner(k)} for k in tensors}}

    @contextmanager
    def reader(manifest, index):
        def read(key):
            assert manifest["tensors"][key]["stage"] == index
            requests.append((index, key))
            return tensors[key]

        yield SimpleNamespace(get_tensor=read)

    monkeypatch.setitem(sys.modules, "nexo.pipeline.large", SimpleNamespace(build=build, reader=reader))
    return tensors, requests


def test_bf16_three_stages_match_monolith_and_restore(mini):
    import mlx.core as mx
    from nexo.pipeline.model import Stage

    tensors, requests = mini
    cuts = [0, 16, 32, 48]
    stages = [Stage(cuts, i) for i in range(3)]
    assert len(requests) == len(tensors)
    assert (0, "model.embed_tokens.weight") in requests
    assert (2, "lm_head.weight") in requests
    assert all(s.layers[0].mlp.down_proj.weight.dtype == mx.bfloat16 for s in stages)
    tokens = np.arange(32, dtype=np.int32)[None, :]
    last, targets = np.array([31], np.int32), np.array([2], np.int32)

    def step(parts):
        inputs = [tokens]
        for s in parts:
            inputs.append(s.forward(inputs[-1], last, targets))
        assert inputs[-1].shape == (1, 4)
        dy = None
        for s, x in reversed(list(zip(parts, inputs))):
            dy, loss = s.backward(x, last, targets, dy)
            if s.final:
                final_loss = loss
            if not s.first:
                assert dy.shape == (1, 32, 128) and dy.dtype == np.float32
        assert dy is None and np.isfinite(final_loss)
        grads = np.concatenate([s.gradients() for s in parts])
        for s in parts:
            s.update(1)
            assert np.any(s.adapters() != 0)
        return inputs[-1], final_loss, grads, np.concatenate([s.adapters() for s in parts])

    expected = step([Stage([0, 48], 0)])
    for actual, ref in zip(step(stages), expected):
        np.testing.assert_array_equal(actual, ref)

    restored = [Stage(cuts, i) for i in range(3)]
    for old, new in zip(stages, restored):
        new.restore(old.state())
    for actual, ref in zip(step(restored), step(stages)):
        np.testing.assert_array_equal(actual, ref)


def test_bf16_rejects_full_output_table_and_wrong_precision(mini):
    import mlx.core as mx
    from nexo.pipeline.model import Stage

    tensors, _ = mini
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
    with pytest.raises(ValueError, match="Cabeza"):
        Stage([0, 47, 48], 1)
    tensors["model.embed_tokens.weight"] = tensors["model.embed_tokens.weight"].astype(mx.float32)
    with pytest.raises(ValueError, match="BF16"):
        Stage([0, 1, 48], 0)
