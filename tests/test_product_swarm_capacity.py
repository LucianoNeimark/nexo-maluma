"""Only synthetic metadata. These tests never need MLX or 14B weight files."""
from bisect import bisect_right
from copy import deepcopy
import hashlib
import json

import pytest

from nexo.pipeline import large
from nexo.product.swarm_capacity import build_table, disk_mib, select, stage_cost

A, C = "N-00000001", "N-00000002"
MIB = 1 << 20
EMBED = 1_557_135_360
BLOCK = 550_537_216
CUTS = [0, 18, 34, 48]


@pytest.fixture
def metadata(tmp_path, monkeypatch):
    config = dict(model_type="qwen2", torch_dtype="bfloat16", tie_word_embeddings=False,
                  num_hidden_layers=48, hidden_size=5120, vocab_size=152064,
                  num_attention_heads=40, num_key_value_heads=8, intermediate_size=13824)
    names = sorted(large.SHARDS)
    mapping = {"model.embed_tokens.weight": names[0], "model.norm.weight": names[7],
               "lm_head.weight": names[7]}
    fields = ["input_layernorm.weight", "post_attention_layernorm.weight"]
    fields += [f"self_attn.{p}_proj.weight" for p in "qkvo"]
    fields += [f"self_attn.{p}_proj.bias" for p in "qkv"]
    fields += [f"mlp.{p}_proj.weight" for p in ("gate", "up", "down")]
    for i in range(48):
        slot = bisect_right([6, 12, 18, 26, 34, 40, 47], i)
        for suffix in fields:
            mapping[f"model.layers.{i}.{suffix}"] = names[slot]
    # Two layers span whole-file boundaries.
    mapping["model.layers.18.self_attn.q_proj.bias"] = names[2]
    mapping["model.layers.33.self_attn.q_proj.weight"] = names[5]
    index = dict(metadata={"total_size": 29_540_067_328}, weight_map=mapping)

    def pin(name, item):
        path = tmp_path / f"{name}.json"
        blob = json.dumps(item).encode()
        path.write_bytes(blob)
        monkeypatch.setitem(large.QWEN14, name + "_sha256", hashlib.sha256(blob).hexdigest())
        return path

    return pin("config", config), pin("index", index)


@pytest.fixture
def table(metadata):
    return build_table(*metadata)


def budget(ram=12288, disk=20000, cached=()):
    return {"ram_mib": ram, "disk_mib": disk, "cached": list(cached)}


def test_pinned_metadata_and_exact_tensor_sizes(table, metadata):
    assert sum(table.shard_bytes.values()) == 29_540_067_328
    assert table.shard_bytes["1"] == EMBED + 6 * BLOCK
    assert table.shard_bytes["3"] == 6 * BLOCK + 5120 * 2
    assert table.shard_bytes["6"] == 6 * BLOCK + 5120**2 * 2
    assert table.shard_bytes["8"] == BLOCK + EMBED + 10240
    assert len(table.stages) == 43 + 946 + 43
    metadata[1].write_bytes(b"{}")
    with pytest.raises(ValueError):
        build_table(*metadata)
    # Existing table answers new requests without reopening either metadata file.
    assert select(table, {n: budget() for n in (A, "B", C)}) is not None


def test_generative_head_extra_files_and_partial_cache(table):
    rows = [stage_cost(table, CUTS, i, []) for i in range(3)]
    assert [r["weights_bytes"] for r in rows] == [
        18 * BLOCK + EMBED, 16 * BLOCK, 14 * BLOCK + EMBED + 10240]
    assert [r["ram_mib"] for r in rows] == [11960, 9425, 9860]
    assert [r["shards"] for r in rows] == [[1, 2, 3], [3, 4, 5, 6], [6, 7, 8]]
    middle = stage_cost(table, CUTS, 1, [3, 6, 8])
    assert middle["download"] == [4, 5]
    size = sum(table.shard_bytes[str(i)] for i in (4, 5))
    assert middle["download_bytes"] == size
    assert middle["disk_mib"] == (size + 2 * (MIB + 8) + MIB - 1) // MIB
    assert disk_mib(middle["shard_bytes"], [5]) < middle["disk_mib"]
    assert disk_mib(middle["shard_bytes"], []) == 0


def test_reverse_endpoints_and_force_only_feasible_cuts(table):
    profiles = {C: budget(11960, 0, [1, 2, 3]), "B": budget(9425, 0, [3, 4, 5, 6]),
                A: budget(9860, 0, [6, 7, 8])}
    original = deepcopy(profiles)
    result = select(table, profiles)
    assert result["cuts"] == CUTS and result["matches_reference_cuts"]
    assert result["stages"] == [C, "B", A] and result["download_bytes"] == 0
    assert json.loads(json.dumps(result)) == result
    for i, name in enumerate(result["stages"]):
        node = result["nodes"][name]
        assert node == stage_cost(table, CUTS, i, profiles[name]["cached"])
        assert not node["download"] and node["disk_mib"] == 0
    assert profiles == original
    profiles["B"]["ram_mib"] -= 1
    assert select(table, profiles) is None


def test_disk_limit_and_download_priority(table):
    profiles = {n: budget() for n in (A, "B", C)}
    profiles[C]["cached"] = [1, 2, 3]
    profiles[A]["cached"] = [6, 7, 8]
    profiles["B"]["cached"] = [3, 4, 5, 6]
    plan = select(table, profiles)
    assert plan["download_bytes"] == 0 and plan["stages"] == [C, "B", A]
    assert plan == select(table, dict(reversed(list(profiles.items()))))
    profiles["B"].update(cached=[], disk_mib=0)
    assert select(table, profiles) is None
    profiles["B"].update(ram_mib=0, disk_mib=50000)
    assert select(table, profiles) is None
    assert select(table, {"B": budget(), C: budget()}) is None


def test_all_cached_balances_and_skips_exhausted_worker(table):
    profiles = {n: budget(cached=range(1, 9)) for n in (A, C, "B")}
    profiles["N-00000003"] = budget(ram=0)
    plan = select(table, profiles)
    assert set(plan["stages"]) == {A, "B", C}
    assert plan["cuts"] == [0, 15, 33, 48]
    assert plan["matches_reference_cuts"] is False


@pytest.mark.parametrize("cuts", [[0, 1, 45, 48], [0, 1, 1, 48], [0, 8, 16, 24], [0, True, 44, 48]])
def test_invalid_cuts(table, cuts):
    with pytest.raises(ValueError):
        stage_cost(table, cuts, 0, [])


@pytest.mark.parametrize("bad", [{"cached": [2, 2]}, {"cached": [False]}, {"cached": [9]},
                                 {"ram_mib": True}, {"disk_mib": -1}, {"ram_mib": 4.5}])
def test_invalid_profile(table, bad):
    with pytest.raises(ValueError):
        select(table, {A: {**budget(), **bad}, C: budget(), "B": budget()})


def test_marginal_download_savings_do_not_overload_one_node():
    from nexo.product.swarm_capacity import Table, _CUTS
    # Splitting the first file three ways saves a few bytes but puts nearly
    # every layer on the last machine. With similar downloads, balance RAM.
    entries = {(i, lo, hi): ((hi-lo)*500*MIB, (2,))
               for cuts in _CUTS for i, (lo, hi) in enumerate(zip(cuts, cuts[1:]))}
    entries[2, 4, 48] = (44*500*MIB, (1,))
    table = Table({"1": 995*MIB, "2": 1000*MIB}, entries)
    profiles = {name: budget(32000, 5000) for name in (A, "B", C)}
    assert select(table, profiles)["cuts"] == [0, 16, 32, 48]
