"""Offline capacity planning for the generative Qwen2.5-14B BF16 path.

The reference at 0a9692c loads full embeddings and an untied vocabulary head,
trains LoRA on the last four layers and fixes cuts to 0/18/34/48. Other layouts
are proposals for a compatible runtime. This planner never loads or fetches weights.

RAM is the exact BF16 tensor size plus the runtime's 1 GiB preflight reserve,
not a peak prediction. It does not separately model activations, LoRA/Adam,
temporary copies, other apps or Metal allocator limits. Supply a current usable
budget already capped by local device limits. Disk covers uncached whole shards
and a conservative header allowance only. Metadata, runtime, output adapters,
temporary downloads and filesystem overhead require separate headroom.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import re

from nexo.pipeline import large

_MIB = 1 << 20
_RESERVE = 1 << 30
_HEADER = _MIB + 8  # uint64 length plus the largest accepted safetensors header
_REFERENCE = (0, 18, 34, 48)
_CUTS = tuple((0, i, j, 48) for i, j in combinations(range(1, 45), 2))
_WORKER = re.compile(r"N-[0-9a-f]{8}")


@dataclass(frozen=True)
class Table:
    shard_bytes: dict[str, int]
    stages: dict[tuple[int, int, int], tuple[int, tuple[int, ...]]]


def _payloads(config, mapping, embedding, norm):
    """Allocate every tensor to its actual file, including split transformer blocks."""
    h, inner = config["hidden_size"], config["intermediate_size"]
    kv = h // config["num_attention_heads"] * config["num_key_value_heads"]
    elements = {"input_layernorm.weight": h, "post_attention_layernorm.weight": h,
                "self_attn.o_proj.weight": h * h}
    for projection, width in (("q", h), ("k", kv), ("v", kv)):
        elements[f"self_attn.{projection}_proj.weight"] = h * width
        elements[f"self_attn.{projection}_proj.bias"] = width
    for projection in ("gate", "up", "down"):
        elements[f"mlp.{projection}_proj.weight"] = h * inner
    extra = {"model.embed_tokens.weight": embedding, "model.norm.weight": norm,
             "lm_head.weight": embedding}
    ids = {name: i for i, name in enumerate(sorted(large.SHARDS), 1)}
    sizes = {str(i): 0 for i in ids.values()}
    blocks = [set() for _ in range(48)]
    for name, file in mapping.items():
        number = ids[file]
        if name in extra:
            size = extra[name]
        else:
            _, _, layer, suffix = name.split(".", 3)
            size = 2 * elements[suffix]
            blocks[int(layer)].add(number)
        sizes[str(number)] += size
    return sizes, blocks, {key: ids[mapping[key]] for key in extra}


def build_table(config_path, index_path) -> Table:
    """Read only the two pinned public JSON files once. Reuse for every roster."""
    paths = [Path(config_path), Path(index_path)]
    if any(p.is_symlink() or not p.is_file() or p.stat().st_size > _MIB for p in paths):
        raise ValueError("Expected two local Qwen 14B metadata files")
    config, index = large.metadata(*paths)
    if (config["model_type"], config["num_hidden_layers"], config["hidden_size"],
            config["vocab_size"]) != ("qwen2", 48, 5120, 152064):
        raise ValueError("Incompatible Qwen 14B configuration")
    embedding, norm, block = large.geometry(config, index)
    sizes, layers, extra = _payloads(config, index["weight_map"], embedding, norm)
    if sum(sizes.values()) != index["metadata"]["total_size"]:
        raise ValueError("Inconsistent shard sizes")
    fixed = ({extra["model.embed_tokens.weight"]}, set(),
             {extra["model.norm.weight"], extra["lm_head.weight"]})
    overhead = (embedding, 0, norm + embedding)
    stages = {}
    for cuts in _CUTS:
        for stage, (start, end) in enumerate(zip(cuts, cuts[1:])):
            key = stage, start, end
            if key not in stages:
                shards = fixed[stage].union(*layers[start:end])
                stages[key] = (block * (end - start) + overhead[stage], tuple(sorted(shards)))
    return Table(sizes, stages)


def _ids(values):
    if (not isinstance(values, (list, tuple, set, frozenset)) or len(values) > 8
            or any(type(i) is not int or not 1 <= i <= 8 for i in values)
            or len(set(values)) != len(values)):
        raise ValueError("Expected unique shard IDs from 1 to 8")
    return set(values)


def disk_mib(shard_bytes, missing):
    """Conservative additional storage; the public index omits actual header lengths."""
    size = sum(shard_bytes[str(i)] + _HEADER for i in _ids(missing))
    return (size + _MIB - 1) // _MIB


def _cost(table, stage, start, end, cached):
    weights, shards = table.stages[stage, start, end]
    payloads = {str(i): table.shard_bytes[str(i)] for i in shards}
    missing = [i for i in shards if i not in cached]
    return dict(stage=stage, start=start, end=end, weights_bytes=weights,
                ram_mib=(weights + _RESERVE + _MIB - 1) // _MIB,
                disk_mib=disk_mib(payloads, missing), shards=list(shards), download=missing,
                shard_bytes=payloads, download_bytes=sum(payloads[str(i)] for i in missing))


def stage_cost(table: Table, cuts, stage_index: int, cached) -> dict:
    """Recompute a proposed assignment locally. The layer interval is [start, end)."""
    if (type(stage_index) is not int or not 0 <= stage_index < 3
            or not isinstance(cuts, (list, tuple)) or len(cuts) != 4
            or any(type(i) is not int for i in cuts)
            or not (cuts[0] == 0 < cuts[1] < cuts[2] <= 44 and cuts[3] == 48)):
        raise ValueError("Expected three contiguous stages with layers 44–47 on the last node")
    return _cost(table, stage_index, cuts[stage_index], cuts[stage_index + 1], _ids(cached))


def select(table: Table, profiles: dict) -> dict | None:
    """Balance peak RAM pressure for plans within 1% of the smallest download.

    Reject large imbalances for marginal savings on shard headers and payloads.
    If no download is needed, only fully cached placements are considered.

    Cached IDs are 1-based and must have passed local SHA-256 checks. A shared
    file is charged once per machine that needs it. No HTTP streaming is assumed.
    """
    if not isinstance(profiles, dict) or "B" not in profiles or len(profiles) > 9:
        raise ValueError("Expected coordinator B and at most eight workers")
    caches = {}
    for name, stats in profiles.items():
        if (not isinstance(name, str) or (name != "B" and not _WORKER.fullmatch(name))
                or not isinstance(stats, dict) or not isinstance(stats.get("cached"), list)
                or any(type(stats.get(k)) is not int or stats[k] < 0 for k in ("ram_mib", "disk_mib"))):
            raise ValueError("Invalid participant budget")
        caches[name] = _ids(stats["cached"])

    @lru_cache(maxsize=None)
    def feasible(name, stage, start, end):
        cost = _cost(table, stage, start, end, caches[name])
        if all(cost[k] <= profiles[name][k] for k in ("ram_mib", "disk_mib")):
            return cost
        return None

    by_download = {}
    for first, last in permutations(sorted(profiles.keys() - {"B"}), 2):
        names = (first, "B", last)
        for cuts in _CUTS:
            _, i, j, _ = cuts
            a = feasible(first, 0, 0, i)
            c = feasible(last, 2, j, 48)
            if a is None or c is None:
                continue
            b = feasible("B", 1, i, j)
            if b is None:
                continue
            costs = (a, b, c)
            total = sum(c["download_bytes"] for c in costs)
            peak = max(c["ram_mib"] / profiles[n]["ram_mib"] for n, c in zip(names, costs))
            spread = max(c["ram_mib"] for c in costs) - min(c["ram_mib"] for c in costs)
            score = (peak, spread, total, cuts != _REFERENCE, names, cuts)
            if total not in by_download or score < by_download[total][0]:
                plan = dict(cuts=list(cuts), stages=list(names), nodes=dict(zip(names, costs)),
                            download_bytes=total, matches_reference_cuts=cuts == _REFERENCE,
                            revision=large.QWEN14["revision"])
                by_download[total] = score, plan
    if not by_download:
        return None
    limit = min(by_download) * 101 // 100
    return min(ranked for size, ranked in by_download.items() if size <= limit)[1]
