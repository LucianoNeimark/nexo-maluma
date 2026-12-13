import pytest

from nexo.weights import WEIGHTS
from scripts.split_capacity import MIB, _qwen14_layout, inventory, plan, qwen14


@pytest.mark.skipif(not (WEIGHTS / "model.safetensors").exists(), reason="Requiere ./nexo.sh setup")
def test_capacity_from_verified_header_and_depth_projection():
    model = inventory(24)
    assert model["kind"] == "verified_weights"
    with (WEIGHTS / "model.safetensors").open("rb") as file:
        header = int.from_bytes(file.read(8), "little")
        assert model["weights_bytes"] == file.seek(0, 2) - header - 8
    assert model["embedding_bytes"] == 76575744
    assert model["block_bytes"] == 8392448
    single = plan(model, [1024 * MIB], [0])
    assert single["cuts"] == [0, 24]
    assert single["static_plus_reserve_bytes"] == [
        model["weights_bytes"] + 4 * 896 * 4 + 24 * (2 * 896 * 8 * 4 + 4 * 8192 * 4)
    ]
    uneven = plan(model, [180 * MIB, 230 * MIB], [32 * MIB, 32 * MIB])
    assert 0 < uneven["cuts"][1] < 12
    assert plan(model, [72 * MIB, 1024 * MIB], [0, 0])["cuts"] is None
    assert plan(model, [300 * MIB], [64 * MIB])["cuts"] is None
    for budgets, reserves in [([0], [0]), ([MIB], [-1]), ([MIB], [])]:
        with pytest.raises(ValueError):
            plan(model, budgets, reserves)

    projected = inventory(4608)
    assert projected["kind"] == "synthetic_depth"
    assert projected["weights_bytes"] == model["weights_bytes"] + 4584 * model["block_bytes"]
    budget = 18186 * MIB
    assert plan(projected, [budget] * 2, [0, 0])["cuts"] is None
    proposal = plan(projected, [budget] * 3, [1024 * MIB] * 3)
    assert proposal["weights_exceed_largest_budget"]
    assert proposal["cuts"][0] == 0 and proposal["cuts"][-1] == 4608
    assert len(set(proposal["cuts"])) == 4
    assert max(proposal["static_plus_reserve_bytes"]) <= budget


def test_qwen14_checks_bf16_totals_and_uses_only_four_output_rows(tmp_path):
    # Build a metadata fixture offline. Shard names matter, individual placements
    # are authenticated by the pinned index hash when using the CLI.
    config = dict(hidden_size=5120, intermediate_size=13824, num_hidden_layers=48,
                  num_attention_heads=40, num_key_value_heads=8, vocab_size=152064,
                  torch_dtype="bfloat16", tie_word_embeddings=False)
    names = ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]
    for i in range(48):
        prefix = f"model.layers.{i}."
        names += [prefix + kind + "_layernorm.weight" for kind in ("input", "post_attention")]
        names += [prefix + f"mlp.{p}_proj.weight" for p in ("gate", "down", "up")]
        names += [prefix + f"self_attn.{p}_proj.weight" for p in "qkvo"]
        names += [prefix + f"self_attn.{p}_proj.bias" for p in "qkv"]
    mapping = {key: f"model-{1 + i % 8:05d}-of-00008.safetensors" for i, key in enumerate(names)}
    index = {"metadata": {"total_size": 29540067328}, "weight_map": mapping}
    model = _qwen14_layout(config, index)
    assert (model["tensors"], model["shards"]) == (579, 8)
    assert model["weights_bytes"] == 29540067328 - (152064 - 4) * 5120 * 2
    budget, reserve = 18186 * MIB, 1024 * MIB
    assert model["weights_bytes"] > 24 * 1024 * MIB
    assert plan(model, [budget], [0])["cuts"] is None
    for n, cuts in [(2, [0, 23, 48]), (3, [0, 14, 31, 48])]:
        layout = plan(model, [budget] * n, [reserve] * n)
        assert layout["cuts"] == cuts and max(layout["static_plus_reserve_bytes"]) <= budget
        expected = model["weights_bytes"] + 4 * 5120 * 2 + n * reserve
        assert sum(layout["static_plus_reserve_bytes"]) == expected + 48 * 1114112

    with pytest.raises(ValueError):
        _qwen14_layout(config, {**index, "metadata": {"total_size": 29540067329}})
    with pytest.raises(ValueError):
        _qwen14_layout(config, {**index, "weight_map": {**mapping, "lm_head.weight": "extra"}})
    with pytest.raises(ValueError):
        _qwen14_layout({**config, "tie_word_embeddings": True}, index)
    del mapping["model.layers.47.self_attn.q_proj.bias"]
    with pytest.raises(ValueError):
        _qwen14_layout(config, index)
    changed = tmp_path / "changed.json"
    changed.write_text("{}")
    with pytest.raises(ValueError, match="revisión"):
        qwen14(changed, changed)
