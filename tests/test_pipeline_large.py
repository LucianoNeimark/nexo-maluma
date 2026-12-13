"""Safety and I/O checks for the optional 14B profile, without the 14B weights."""
import hashlib
import math

import pytest

from nexo.pipeline import large


def test_14b_manifest_assignment_and_budget(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="cortes"):
        large.build([0, 16, 32, 48])
    monkeypatch.delenv("NEXO_SPLIT_14B", raising=False)
    with pytest.raises(ValueError, match="NEXO_SPLIT_14B"):
        large.build(large.CUTS)
    monkeypatch.setenv("NEXO_SPLIT_14B", str(tmp_path))
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="revisión"):
        large.build(large.CUTS)

    # Isolate ownership decisions from the tensor geometry and hash checks
    # exercised in test_pipeline_capacity. No metadata or weights are downloaded.
    config = dict(hidden_size=5120, num_attention_heads=40, num_key_value_heads=8)
    shard = next(iter(large.SHARDS))
    names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    names += [f"model.layers.{i}.mlp.down_proj.weight" for i in range(48)]
    index = {"weight_map": dict.fromkeys(names, shard)}
    monkeypatch.setattr(large, "metadata", lambda *_: (config, index))
    monkeypatch.setattr(large, "geometry", lambda *_: (1557135360, 10240, 550537216))
    monkeypatch.setattr(large.fixed, "verify_config", lambda: None)
    manifest = large.build(large.CUTS)
    assert manifest["head"] == {"tied": False, "rows": [32, 33, 34, 35]}
    assert len(manifest["shards"]) == 8 and manifest["quantization"] is None
    owners = [manifest["tensors"][name]["stage"] for name in names]
    assert owners == [0, 2, 2] + [0] * 14 + [1] * 17 + [2] * 17
    assert [math.ceil((s["training_bytes"] + large.RESERVE) / 2**20)
            for s in manifest["stages"]] == [11923, 12016, 12016]

    monkeypatch.setattr(large, "_device_limit", lambda: 20 << 30)
    for value in ("", "-1", "nan", "12015"):
        monkeypatch.setenv("NEXO_SPLIT_BUDGET_MIB", value)
        with pytest.raises(ValueError, match="resupuesto"):
            with large.reader(manifest, 2):
                pytest.fail("Presupuesto inválido aceptado")
    monkeypatch.setenv("NEXO_SPLIT_BUDGET_MIB", "12016")
    large._require_budget(manifest["stages"][2]["training_bytes"])
    monkeypatch.setattr(large, "_device_limit", lambda: 11 << 30)
    with pytest.raises(ValueError, match="insuficiente"):
        large._require_budget(manifest["stages"][2]["training_bytes"])


def test_bf16_shard_reader_loads_only_assigned_rows(monkeypatch, tmp_path):
    import mlx.core as mx

    head = mx.arange(80, dtype=mx.bfloat16).reshape(40, 2)
    norm = mx.array([1.25, -2.5], dtype=mx.bfloat16)
    path = tmp_path / "tiny.safetensors"
    mx.save_safetensors(str(path), {"lm_head.weight": head, "model.norm.weight": norm})
    manifest = {
        "stages": [{"training_bytes": 1024}] * 3,
        "shards": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
        "tensors": {
            "lm_head.weight": {"stage": 2, "shard": path.name},
            "model.norm.weight": {"stage": 2, "shard": path.name},
            "model.embed_tokens.weight": {"stage": 0, "shard": "missing.safetensors"},
        },
    }
    monkeypatch.setattr(large, "build", lambda cuts: manifest)
    monkeypatch.setenv("NEXO_SPLIT_14B", str(tmp_path))
    monkeypatch.setenv("NEXO_SPLIT_BUDGET_MIB", "4096")
    with large.reader(manifest, 2) as store:
        actual = store.get_tensor("lm_head.weight")
        assert actual.dtype == mx.bfloat16 and actual.shape == (4, 2)
        assert mx.array_equal(actual, head[32:36]).item()
        assert mx.array_equal(store.get_tensor("model.norm.weight"), norm).item()
        with pytest.raises(ValueError, match="fuera"):
            store.get_tensor("model.embed_tokens.weight")
    with pytest.raises(ValueError, match="manifiesto"):
        with large.reader({**manifest, "shards": {}}, 2):
            pytest.fail("Manifiesto cambiado aceptado")
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="SHA-256"):
        with large.reader(manifest, 2):
            pytest.fail("Fragmento truncado aceptado")


def test_refuse_14b_in_local_processes_and_bound_activation_size(monkeypatch, tmp_path):
    import asyncio
    import numpy as np

    from nexo.pipeline import engine, runtime
    from nexo.pipeline.profile import profile
    from nexo.pipeline.session import Pipeline
    from nexo.pipeline.transport import Hub

    layout = profile(large.CUTS)
    assert layout.hidden == 5120 and layout.adapter_per_layer == 49152
    with pytest.raises(ValueError):
        profile([0, 48])
    with pytest.raises(ValueError):
        runtime.validate_batch(0, np.zeros((1, 129), np.int32), np.array([1], np.int32),
                               np.array([0], np.int32), layout)
    monkeypatch.setenv("NEXO_SPLIT_14B", str(tmp_path))
    monkeypatch.setenv("NEXO_SPLIT_NODES", "local,local,local")
    with pytest.raises(ValueError):
        engine.topology()
    monkeypatch.delenv("NEXO_SPLIT_CUTS", raising=False)
    monkeypatch.setenv("NEXO_SPLIT_NODES", "A,local,C")
    assert engine.topology() == (["A", None, "C"], large.CUTS)
    with pytest.raises(RuntimeError):
        engine.Engine(tmp_path, Hub(""))._ready()

    async def exercise():
        with pytest.raises(ValueError):
            async with Pipeline(large.CUTS):
                pytest.fail("Nunca se deben materializar tres partes de 14B en una Mac.")

    asyncio.run(exercise())
