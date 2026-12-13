"""CPU tests with a miniature, untied 48-block Qwen2 and real BF16 files."""
import hashlib
import json
from bisect import bisect_right

import numpy as np
import pytest

from nexo.drafts import finetune, shard14, stream14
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
                # Shard 5 straddles both stage boundaries.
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
    assert sorted(checked) == [str(p) for p in files[4:5]]
    changed = files[4]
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
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    assert shard14.CUTS == (0, 27, 31, 48)
    tokens = np.array([[1, 2, 4]], np.int32)
    x = tokens
    keys = set()
    for i, count in enumerate((27, 4, 17)):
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
    optim.Adam(learning_rate=1e-3).update(model, grads)
    model.eval()
    after = model.lm_head(model.model(mx.array(x)))
    assert mx.all(mx.isfinite(after)).item() and not mx.array_equal(logits, after).item()

    adapter = tmp_path / "adapters.safetensors"
    mx.save_safetensors(adapter, dict(tree_flatten(model.trainable_parameters())))
    for restored in (shard14.load_stage(tmp_path, 2), mini):
        restored.freeze()
        linear_to_lora_layers(restored, 4, finetune.LORA)
        restored.load_weights(list(mx.load(adapter).items()), strict=False)
        restored.eval()
        actual = restored.lm_head(restored.model(mx.array(tokens if restored is mini else x)))
        assert mx.array_equal(actual, after).item()


@pytest.fixture
def streamed(mini, tmp_path, monkeypatch):
    import httpx

    payloads = {}
    for name in large.SHARDS:
        file = tmp_path / name
        payloads[name] = file.read_bytes()
        file.unlink()
    calls = []

    def exchange(request):
        assert "authorization" not in request.headers
        assert request.headers["accept-encoding"] == "identity"
        assert request.url.scheme == "https"
        if request.url.host == "huggingface.co":
            name = request.url.path.split("/")[-1]
            assert request.url.path == f"/{large.QWEN14['model']}/resolve/{shard14.REVISION}/{name}"
            calls.append(name)
            return httpx.Response(302, headers={"Location": f"https://cas-bridge.xethub.hf.co/{name}"})
        assert request.url.host == "cas-bridge.xethub.hf.co"
        return httpx.Response(200, stream=httpx.ByteStream(payloads[request.url.path[1:]]))

    client = httpx.Client

    def offline(**kwargs):
        assert kwargs["trust_env"] is kwargs["follow_redirects"] is False
        return client(transport=httpx.MockTransport(exchange), **kwargs)

    monkeypatch.setattr(httpx, "Client", offline)
    monkeypatch.setattr(stream14, "_memory", lambda: (16 << 30, 0))
    monkeypatch.setattr(stream14, "CHUNK", 37)  # Odd boundaries split BF16 words.
    return payloads, calls


def test_https_only_keeps_the_middle_blocks_and_never_saves_shards(streamed, mini, tmp_path):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    _, calls = streamed
    before = set(tmp_path.iterdir())
    stage = shard14.FrozenStage(tmp_path, 1, stream_budget=2 << 30)
    assert calls == list(large.SHARDS)[4:5]
    assert set(tmp_path.iterdir()) == before
    params = dict(tree_flatten(stage.model.parameters()))
    reference = dict(tree_flatten(mini.parameters()))
    assert len(params) == 4 * 12
    assert sum(a.nbytes for a in params.values()) == shard14.stage_bytes(tmp_path, 1)
    assert all(mx.array_equal(value, reference[name]).item() for name, value in params.items())
    x = np.ones((1, 3, 16), np.float32)
    expected = mx.array(x, dtype=mx.bfloat16)
    for layer in mini.layers[27:31]:
        expected = layer(expected, mask="causal")
    np.testing.assert_array_equal(stage(x), np.array(expected.astype(mx.float32)))


@pytest.mark.parametrize("error", ["hash", "truncated", "extra", "size", "header", "pressure"])
def test_stream_fails_before_attaching_unverified_weights(streamed, tmp_path, monkeypatch, error):
    payloads, calls = streamed
    shard = list(large.SHARDS)[4]
    data = payloads[shard]
    if error == "hash":
        # Corrupt a skipped tensor. Integrity still covers the whole file.
        offset = int.from_bytes(data[:8], "little") + 8
        spec = json.loads(data[8:offset])["model.layers.26.self_attn.q_proj.weight"]
        offset += spec["data_offsets"][0]
        data = data[:offset] + bytes([data[offset] ^ 1]) + data[offset + 1:]
    elif error == "truncated":
        data = data[:-1]
    elif error == "extra":
        data += b"extra"
    elif error == "size":
        data = (1 << 31).to_bytes(8, "little") + data[8:]
    elif error == "header":
        data = data.replace(b"BF16", b"FP32", 1)
    else:
        readings = iter([(16 << 30, 0), (16 << 30, 9)])
        monkeypatch.setattr(stream14, "_memory", lambda: next(readings))
    payloads[shard] = data
    monkeypatch.setattr(shard14, "_build_stage", lambda *_: pytest.fail("Pesos no verificados"))
    with pytest.raises(MemoryError if error == "pressure" else ValueError):
        shard14.FrozenStage(tmp_path, 1, stream_budget=2 << 30)
    assert calls == [shard]


def test_stream_preflight_rejects_low_ram_and_disallowed_stages(streamed, tmp_path, monkeypatch):
    _, calls = streamed
    with pytest.raises(ValueError, match="etapa 1"):
        shard14.FrozenStage(tmp_path, 0, stream_budget=2 << 30)
    with pytest.raises(MemoryError, match="presupuesto"):
        shard14.FrozenStage(tmp_path, 1, stream_budget=512)
    monkeypatch.setattr(stream14, "_memory", lambda: (100, 0))
    with pytest.raises(MemoryError, match="insuficiente"):
        shard14.FrozenStage(tmp_path, 1, stream_budget=2 << 30)
    assert not calls


@pytest.mark.parametrize("location", ["http://huggingface.co/x", "https://hf.co.example.org/x",
                                      "https://a.hf.co:5001/x", "https://user@huggingface.co/x"])
def test_stream_only_follows_https_hub_redirects(location):
    import httpx

    def redirect(request):
        return httpx.Response(302, headers={"Location": location})

    with httpx.Client(transport=httpx.MockTransport(redirect)) as client:
        with pytest.raises(ValueError, match="Redirección"):
            with stream14._download(client, next(iter(large.SHARDS))):
                pytest.fail("Destino no permitido")


def test_disk_groups_match_resident_prefix(mini, tmp_path):
    x = np.array([[1, 2, 4]], np.int32)
    expected = shard14.FrozenStage(tmp_path, 0)(x)
    prefix = shard14.FrozenStage(tmp_path, 0, block_layers=6)
    np.testing.assert_array_equal(prefix(x), expected)
    assert shard14.resident_bytes(tmp_path, 0, 6) < shard14.stage_bytes(tmp_path, 0)
    with pytest.raises(ValueError):
        shard14.FrozenStage(tmp_path, 1, block_layers=6)
    with pytest.raises(ValueError):
        shard14.load_stage(tmp_path, 0, start=14, stop=28)
    for invalid in (-1, 9, True, 2.2):
        with pytest.raises(ValueError):
            shard14.FrozenStage(tmp_path, 0, block_layers=invalid)
