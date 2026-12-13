"""Static memory accounting for Nexo's Qwen2 stage layout. Never runs the model."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from nexo.pipeline.manifest import HEAD_IDS, RANK, build, verify_config

MIB = 1 << 20
QWEN14 = {
    "model": "Qwen/Qwen2.5-14B-Instruct",
    "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    "config_sha256": "0f2085dbbe2ee251bd6a6a0797d84a6ce34436044d629aa3cba793b43d311a9e",
    "index_sha256": "46627f7a9e851d9cede6a7a4c49999082148ced9c22d2b9cfaaa5ba8b65dc68f",
}


def local_budget():
    """The recommended unified working set is an upper limit, not free RAM."""
    try:
        ram = int(subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL, timeout=5
        ))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("No se pudo medir RAM. Indicá --budgets-mib.") from exc

    import mlx.core as mx

    info = mx.device_info()
    budget = min(ram, int(info["max_recommended_working_set_size"]))
    return {"device": info["device_name"], "ram_bytes": ram, "budget_bytes": budget}


def inventory(depth):
    """Hash actual files in bounded chunks, then scale *only* the depth on paper."""
    source = build([0, 24])
    config = verify_config()
    layers = [0] * config["num_hidden_layers"]
    embedding = norm = 0
    for name, tensor in source["tensors"].items():
        if name.startswith("model.layers."):
            layers[int(name.split(".")[2])] += tensor["bytes"]
        elif name.startswith("model.embed_tokens."):
            embedding += tensor["bytes"]
        else:
            norm += tensor["bytes"]
    if len(set(layers)) != 1 or depth < len(layers):
        raise ValueError("Se requieren bloques homogéneos y al menos 24 capas.")

    return _layout(
        {**config, "num_hidden_layers": depth}, embedding, norm, layers[0],
        kind="verified_weights" if depth == len(layers) else "synthetic_depth",
        source={k: source[k] for k in ("model", "revision", "sha256", "config_sha256")},
    )


def _layout(config, embedding, norm, block, *, kind, source, head_rows=0):
    hidden = config["hidden_size"]
    kv = hidden // config["num_attention_heads"] * config["num_key_value_heads"]
    frozen_a = 2 * hidden * RANK * 4
    trainable_b = (hidden + kv) * RANK * 4
    return {
        "schema": "nexo.capacity.v1",
        "kind": kind, "source": source, "config": config,
        "embedding_bytes": embedding,
        "norm_bytes": norm,
        "head_fp32_bytes": len(HEAD_IDS) * hidden * 4,
        "block_bytes": block,
        "untied_head_rows_bytes": head_rows,
        "weights_bytes": embedding + norm + config["num_hidden_layers"] * block + head_rows,
        # Q/V projections, float32 A + B + gradient + both Adam moments.
        "lora_grad_adam_per_block_bytes": frozen_a + 4 * trainable_b,
    }


def _verified_json(path, expected):
    with Path(path).open("rb") as stream:
        raw = stream.read(1 << 20)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Los metadatos no corresponden a la revisión fijada de Qwen 14B.")
    return json.loads(raw)


def qwen14(config_path, index_path):
    """Check published metadata only. Never fetch or deserialize any 14B shard."""
    config = _verified_json(config_path, QWEN14["config_sha256"])
    index = _verified_json(index_path, QWEN14["index_sha256"])
    return _qwen14_layout(config, index)


def _qwen14_layout(config, index):
    if config["torch_dtype"] != "bfloat16" or config["tie_word_embeddings"]:
        raise ValueError("Se esperaba Qwen 14B BF16 con cabeza independiente.")
    hidden = config["hidden_size"]
    kv = hidden // config["num_attention_heads"] * config["num_key_value_heads"]
    inner = config["intermediate_size"]
    depth = config["num_hidden_layers"]
    embedding = hidden * config["vocab_size"] * 2
    norm = hidden * 2
    elements = {
        "input_layernorm.weight": hidden, "post_attention_layernorm.weight": hidden,
        "self_attn.q_proj.weight": hidden * hidden, "self_attn.q_proj.bias": hidden,
        "self_attn.k_proj.weight": hidden * kv, "self_attn.k_proj.bias": kv,
        "self_attn.v_proj.weight": hidden * kv, "self_attn.v_proj.bias": kv,
        "self_attn.o_proj.weight": hidden * hidden,
        "mlp.gate_proj.weight": hidden * inner, "mlp.up_proj.weight": hidden * inner,
        "mlp.down_proj.weight": hidden * inner,
    }
    block = 2 * sum(elements.values())
    names = {f"model.layers.{i}.{k}" for i in range(depth) for k in elements}
    names.update(("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"))
    shards = {f"model-{i:05d}-of-00008.safetensors" for i in range(1, 9)}
    mapped = index["weight_map"]
    total = 2 * embedding + norm + depth * block
    if (mapped.keys() != names or set(mapped.values()) != shards
            or index["metadata"]["total_size"] != total):
        raise ValueError("El mapa o el tamaño del índice no coincide con la arquitectura.")
    # Keep the full input embedding. Classification only needs four BF16 rows
    # of lm_head. The training plan budgets those same rows in float32 instead.
    result = _layout(config, embedding, norm, block, kind="verified_metadata",
                     source=QWEN14, head_rows=hidden * len(HEAD_IDS) * 2)
    result.update(index_total_bytes=total, tensors=len(names), shards=len(shards))
    return result


def plan(model, budgets, reserves):
    """Balance static load as a fraction of each device budget, with intact blocks."""
    n = len(budgets)
    if (not 1 <= n <= 3 or n != len(reserves) or min(budgets) <= 0 or min(reserves) < 0):
        raise ValueError("Usá de uno a tres presupuestos positivos con sus reservas.")
    depth = model["config"]["num_hidden_layers"]
    fixed = list(reserves)
    fixed[0] += model["embedding_bytes"]
    fixed[-1] += model["norm_bytes"] + model["head_fp32_bytes"]
    block = model["block_bytes"] + model["lora_grad_adam_per_block_bytes"]
    capacity = [max(0, (b - f) // block) for b, f in zip(budgets, fixed)]
    result = {
        "budgets_bytes": budgets, "reserves_bytes": reserves,
        "weights_exceed_largest_budget": model["weights_bytes"] > max(budgets),
        "max_blocks": capacity, "cuts": None, "static_plus_reserve_bytes": None,
    }
    if min(capacity) < 1 or sum(capacity) < depth:
        return result
    counts = [1] * n
    for _ in range(depth - n):
        i = min((j for j in range(n) if counts[j] < capacity[j]),
                key=lambda j: (fixed[j] + (counts[j] + 1) * block) / budgets[j])
        counts[i] += 1
    cuts = [0]
    for count in counts:
        cuts.append(cuts[-1] + count)
    result.update(cuts=cuts, static_plus_reserve_bytes=[
        f + c * block for f, c in zip(fixed, counts)
    ])
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Presupuesto estático sin materializar pesos. Un corte posible no certifica "
                    "que entrenar entre en memoria. No mide activaciones ni buffers temporales."
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--depth", type=int, default=24,
                        help="24 usa los pesos verificados. Mayor a 24 es una proyección sintética.")
    inputs.add_argument("--qwen14", nargs=2, metavar=("CONFIG", "INDEX"), type=Path,
                        help="Verifica config.json e índice de Qwen2.5-14B-Instruct sin abrir pesos.")
    parser.add_argument("--budgets-mib", nargs="+", type=int,
                        help="Uno por Mac en orden de etapa. Por defecto mide esta Mac con MLX.")
    parser.add_argument("--reserve-mib", nargs="+", type=int, default=[0],
                        help="Margen para activaciones, buffers y otros procesos, común o por Mac.")
    args = parser.parse_args()
    try:
        hardware = None if args.budgets_mib else local_budget()
        budgets = ([hardware["budget_bytes"]] if hardware
                   else [b * MIB for b in args.budgets_mib])
        reserves = [r * MIB for r in args.reserve_mib]
        if len(reserves) == 1:
            reserves *= len(budgets)
        model = qwen14(*args.qwen14) if args.qwen14 else inventory(args.depth)
        result = plan(model, budgets, reserves)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"hardware": hardware, "model": model, "plan": result,
                      "execution_verified": False}, indent=2))


if __name__ == "__main__":
    main()
