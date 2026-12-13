"""CPU tests with a miniature, untied 48-block Qwen2 and real BF16 files."""
import hashlib
import json
from bisect import bisect_right

import numpy as np
import pytest

from nexo.drafts import finetune, shard14
from nexo.pipeline import large


@pytest.mark.parametrize("index", [True, -1, 3, 0.0, "1"])
def test_invalid_stage_rejected_before_io(tmp_path, index):
    for call in (shard14.stage_bytes, shard14.verify_stage, shard14.load_stage, shard14.FrozenStage):
        with pytest.raises(ValueError, match="Etapa"):
            call(tmp_path, index)


def test_wire_contract_before_mlx(tmp_path, monkeypatch):
    assert (shard14.WIDTH, shard14.VOCAB, shard14.MAX_TOKENS) == (5120, 152064, 384)
    with pytest.raises(ValueError, match="congelada"):
        shard14.FrozenStage(tmp_path, 2)
    monkeypatch.setattr(shard14, "load_stage", lambda *_: None)
    first, middle = (shard14.FrozenStage(tmp_path, i) for i in (0, 1))
    for bad in (None, [[1]], np.array(1), np.zeros((1, 0), np.int32),
                np.zeros((2, 1), np.int32), np.zeros((1, 385), np.int32),
                np.zeros((1, 1, 1), np.int32), np.zeros((1, 1), np.int64),
                np.array([[-1]], np.int32), np.array([[152064]], np.int32)):
        with pytest.raises(ValueError):
            first(bad)
    for bad in (np.zeros((1, 1), np.float32), np.zeros((1, 1, 5120), np.float64),
                np.zeros((1, 1, 5119), np.float32), np.zeros((1, 385, 5120), np.float32),
                np.full((1, 1, 5120), np.nan, np.float32),
                np.full((1, 1, 5120), np.inf, np.float32)):
        with pytest.raises(ValueError):
            middle(bad)


@pytest.fixture
def mini(tmp_path, monkeypatch):
    import mlx.core as mx

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    with mx.stream(mx.cpu):
        from mlx.utils import tree_flatten
        from mlx_lm.models.qwen2 import Model, ModelArgs

        config = dict(model_type="qwen2", num_hidden_layers=48, hidden_size=16,
                      intermediate_size=24, num_attention_heads=2, num_key_value_heads=1,
                      vocab_size=48, rms_norm_eps=1e-6, torch_dtype="bfloat16",
                      tie_word_embeddings=False)
        monkeypatch.setattr(shard14, "WIDTH", config["hidden_size"])
        monkeypatch.setattr(shard14, "VOCAB", config["vocab_size"])
        monkeypatch.setattr(shard14, "_verified", {})
        mx.random.seed(42)
        model = Model(ModelArgs.from_dict(config))
        model.set_dtype(mx.bfloat16)
        model.eval()
        params = dict(tree_flatten(model.parameters()))
        shards = {name: {} for name in large.SHARDS}
        mapping = {}
        for key, param in params.items():
            if key.startswith("model.layers."):
                # Shards 3 and 6 straddle the two stage boundaries.
                slot = bisect_right([5, 12, 19, 26, 33, 41, 47], int(key.split(".")[2]))
            else:
                slot = 0 if key == "model.embed_tokens.weight" else 7
            name = list(shards)[slot]
            mapping[key] = name
            shards[name][key] = param

        def sha(file):
            return hashlib.sha256((tmp_path / file).read_bytes()).hexdigest()

        for name, tensors in shards.items():
            mx.save_safetensors(tmp_path / name, tensors)
            monkeypatch.setitem(large.SHARDS, name, sha(name))
        inventory = {"metadata": {"total_size": sum(a.nbytes for a in params.values())},
                     "weight_map": mapping}
        for name, contents, pin in (("config.json", config, "config_sha256"),
                                    ("model.safetensors.index.json", inventory, "index_sha256")):
            (tmp_path / name).write_text(json.dumps(contents))
            monkeypatch.setitem(large.QWEN14, pin, sha(name))
        yield model


def test_stage_verification_only_requires_its_shards_and_rechecks_changes(mini, tmp_path, monkeypatch):
    files = [tmp_path / name for name in large.SHARDS]
    for unused in files[:2] + files[6:]:
        unused.unlink()
    original = hashlib.file_digest
    checked = []

    def digest(stream, algorithm):
        checked.append(stream.name)
        return original(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", digest)
    shard14.verify_stage(tmp_path, 1)
    shard14.load_stage(tmp_path, 1)
    assert sorted(checked) == [str(p) for p in files[2:6]]
    changed = files[2]
    data = changed.read_bytes()
    changed.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        shard14.load_stage(tmp_path, 1)
    with pytest.raises(ValueError, match="fragmento"):
        shard14.verify_stage(tmp_path, 0)
    assert shard14.stage_bytes(tmp_path, 0) > 0
    for name in ("config.json", "model.safetensors.index.json"):
        path = tmp_path / name
        original_bytes = path.read_bytes()
        path.write_bytes(original_bytes + b" ")
        with pytest.raises(ValueError, match="revisión"):
            shard14.verify_stage(tmp_path, 1)
        path.write_bytes(original_bytes)


def test_three_stages_match_full_qwen2_and_train_absolute_lora(mini, tmp_path):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    assert shard14.CUTS == (0, 18, 34, 48)
    tokens = np.array([[1, 2, 4]], np.int32)
    x = tokens
    keys = set()
    for i, count in enumerate((18, 16, 14)):
        if i < 2:
            prefix = shard14.FrozenStage(tmp_path, i)
            model = prefix.model
            x = prefix(x)
            assert x.dtype == np.float32 and x.shape == (1, 3, 16) and np.isfinite(x).all()
        else:
            model = shard14.load_stage(tmp_path, 2)
        assert len(model.layers) == count
        assert not tree_flatten(model.trainable_parameters())
        assert hasattr(model.model, "embed_tokens") == (i == 0)
        assert hasattr(model.model, "norm") == hasattr(model, "lm_head") == (i == 2)
        params = dict(tree_flatten(model.parameters()))
        assert not keys.intersection(params)
        keys.update(params)
        assert all(a.dtype == mx.bfloat16 for a in params.values())
        assert sum(a.nbytes for a in params.values()) == shard14.stage_bytes(tmp_path, i)
    assert keys == dict(tree_flatten(mini.parameters())).keys()
    hidden = model.model(mx.array(x))
    assert hidden.dtype == mx.bfloat16
    logits = model.lm_head(hidden)
    assert logits.shape == (1, 3, 48)
    assert mx.array_equal(logits, mini(mx.array(tokens))).item()

    linear_to_lora_layers(model, 4, finetune.LORA)
    params = dict(tree_flatten(model.trainable_parameters()))
    assert set(params) == {
        f"model.layers.{i}.{name}.lora_{letter}" for i in range(44, 48)
        for name in finetune.LORA["keys"] for letter in ("a", "b")
    }
    model.train()

    def loss():
        prediction = model.lm_head(model.model(mx.array(x)))
        return nn.losses.cross_entropy(prediction.astype(mx.float32), mx.array(tokens)).mean()

    value, grads = nn.value_and_grad(model, loss)()
    assert np.isfinite(value.item())
    assert any(mx.any(g != 0).item() for _, g in tree_flatten(grads))
    key = "model.layers.47.self_attn.v_proj.lora_b"
    model.load_weights([(key, mx.ones_like(params[key]))], strict=False)
    assert mx.all(model.layers[-1].self_attn.v_proj.lora_b == 1).item()
