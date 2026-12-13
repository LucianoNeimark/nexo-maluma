"""Opt-in BF16 Qwen2.5-14B inventory and bounded per-stage reads."""
import hashlib
import json
import math
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import manifest as fixed

CUTS = [0, 14, 31, 48]
RESERVE = 3 << 30
QWEN14 = {
    "model": "Qwen/Qwen2.5-14B-Instruct",
    "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    "config_sha256": "0f2085dbbe2ee251bd6a6a0797d84a6ce34436044d629aa3cba793b43d311a9e",
    "index_sha256": "46627f7a9e851d9cede6a7a4c49999082148ced9c22d2b9cfaaa5ba8b65dc68f",
}
# Hugging Face LFS SHA-256 values from the revision above.
SHARDS = {
    "model-00001-of-00008.safetensors": "b477be7572f0ab3ae3cbba38d508cc33e70600b2045669c4ad848051c3432094",
    "model-00002-of-00008.safetensors": "eb356aacae443e30f52712b1e98fadf206976365e2f5ee886321b0bb38c7cea8",
    "model-00003-of-00008.safetensors": "cee9dbdf738ce61adb21c70ad5c5585747caaab6457c9ffc3bfa20d73127c2c6",
    "model-00004-of-00008.safetensors": "b1201a6edcac8ef96a37040524fe37a5a84e446513ed40491e764a37302385fa",
    "model-00005-of-00008.safetensors": "fbbda3cdee31895d0c57d617449af5579d219df34f3d63f7a23acbfe7fb0a647",
    "model-00006-of-00008.safetensors": "f7ac652aa101717c97cfeccf5109985cca5b04529b57d3f4d2ec7a802266296b",
    "model-00007-of-00008.safetensors": "e9115e615b575acb6e8b3a06524b32cbf7f680f07517125e4334f62c3f4acb0d",
    "model-00008-of-00008.safetensors": "a77f603d8368749c19d3ac9cf2a300e476edcc794ea41af8e473ee12935eadb8"
}


def _verified_json(path, expected):
    with Path(path).open("rb") as stream:
        raw = stream.read(1 << 20)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Los metadatos no corresponden a la revisión fijada de Qwen 14B.")
    return json.loads(raw)


def metadata(config_path, index_path):
    """Check published metadata only. Never fetch or deserialize any 14B shard."""
    config = _verified_json(config_path, QWEN14["config_sha256"])
    index = _verified_json(index_path, QWEN14["index_sha256"])
    return config, index


def geometry(config, index):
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
    mapped = index["weight_map"]
    total = 2 * embedding + norm + depth * block
    if (mapped.keys() != names or set(mapped.values()) != SHARDS.keys()
            or index["metadata"]["total_size"] != total):
        raise ValueError("El mapa o el tamaño del índice no coincide con la arquitectura.")
    return embedding, norm, block


def optimizer_bytes(config):
    """Per block, float32 A + B + gradient + both Adam moments for Q and V."""
    hidden = config["hidden_size"]
    kv = hidden // config["num_attention_heads"] * config["num_key_value_heads"]
    frozen_a = 2 * hidden * fixed.RANK * 4
    trainable_b = (hidden + kv) * fixed.RANK * 4
    return frozen_a + 4 * trainable_b


def _root():
    path = os.getenv("NEXO_SPLIT_14B")
    if not path:
        raise ValueError("Falta NEXO_SPLIT_14B.")
    return Path(path)


def build(cuts):
    if cuts != CUTS or any(type(c) is not int for c in cuts):
        raise ValueError("Qwen 14B requiere cortes 0,14,31,48.")
    root = _root()
    config, index = metadata(root / "config.json", root / "model.safetensors.index.json")
    embedding, norm, block = geometry(config, index)
    fixed.verify_config()  # Reuse exactly the MVP tokenizer and prompt IDs.
    stages = []
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        size = block * (end - start)
        if i == 0:
            size += embedding
        if i == 2:
            size += norm + len(fixed.HEAD_IDS) * config["hidden_size"] * 4
        stages.append({"index": i, "from": start, "to": end - 1, "bytes": size,
                       "training_bytes": size + (end - start) * optimizer_bytes(config)})
    tensors = {}
    for name, shard in index["weight_map"].items():
        if name.startswith("model.layers."):
            layer = int(name.split(".")[2])
            owner = next(s["index"] for s in stages if s["from"] <= layer <= s["to"])
        else:
            owner = 0 if name == "model.embed_tokens.weight" else 2
        tensors[name] = {"stage": owner, "shard": shard}
    return {
        "schema": "nexo.split.v1", **QWEN14, "config": config, "shards": SHARDS.copy(),
        "tokenizer": {k: v for k, v in fixed.FILES.items() if "tokenizer" in k},
        "quantization": None, "head": {"tied": False, "rows": list(fixed.HEAD_IDS)},
        "lora": {"seed": fixed.SEED, "rank": fixed.RANK, "scale": fixed.SCALE,
                 "train": ["q_proj.B", "v_proj.B"]},
        "optimizer": {"name": "Adam", "lr": fixed.RATE, "bias_correction": True},
        "cuts": list(cuts), "stages": stages, "tensors": tensors,
    }


def _device_limit():
    import mlx.core as mx

    device = mx.device_info()
    return min(device["memory_size"], device["max_recommended_working_set_size"])


def _require_budget(training_bytes):
    raw = os.getenv("NEXO_SPLIT_BUDGET_MIB", "")
    if not raw.isascii() or not raw.isdecimal() or int(raw) <= 0:
        raise ValueError("Indicá un presupuesto local en NEXO_SPLIT_BUDGET_MIB.")
    needed = training_bytes + RESERVE
    if int(raw) << 20 < needed or _device_limit() < needed:
        raise ValueError(f"Presupuesto insuficiente. Se requieren al menos {math.ceil(needed / 2**20)} MiB.")


class _Store:
    def __init__(self, entries):
        self.entries = entries

    def get_tensor(self, name):
        if name not in self.entries:
            raise ValueError("Tensor fuera de la etapa asignada.")
        import mlx.core as mx
        import numpy as np

        # The installed safetensors MLX backend goes through NumPy, which does
        # not recognize bfloat16. Preserve the raw 16-bit words without casting.
        stream, offset, shape = self.entries[name]
        stream.seek(offset)
        words = np.fromfile(stream, dtype="<u2", count=math.prod(shape))
        return mx.array(words.reshape(shape)).view(mx.bfloat16)


def _entries(stream, names):
    stream.seek(0)
    size = int.from_bytes(stream.read(8), "little")
    if not 0 < size <= 1 << 20:
        raise ValueError("Cabecera 14B inválida.")
    header = json.loads(stream.read(size))
    entries = {}
    for name in names:
        spec = header[name]
        shape = spec["shape"]
        start, end = spec["data_offsets"]
        if (spec["dtype"] != "BF16" or end - start != 2 * math.prod(shape)
                or start < 0 or end + size + 8 > os.fstat(stream.fileno()).st_size):
            raise ValueError("Tensor 14B incompatible.")
        if name == "lm_head.weight":
            if len(shape) != 2 or shape[0] <= fixed.HEAD_IDS[-1]:
                raise ValueError("Cabeza 14B incompatible.")
            start += fixed.HEAD_IDS[0] * shape[1] * 2
            shape = [len(fixed.HEAD_IDS), shape[1]]
        entries[name] = (stream, 8 + size + start, shape)
    return entries


@contextmanager
def reader(manifest, index):
    """Validate this stage's files and read through those same descriptors."""
    if type(index) is not int or not 0 <= index < 3 or manifest != build(CUTS):
        raise ValueError("Etapa o manifiesto de Qwen 14B inválido.")
    _require_budget(manifest["stages"][index]["training_bytes"])
    assigned = {}
    for name, record in manifest["tensors"].items():
        if record["stage"] == index:
            assigned.setdefault(record["shard"], []).append(name)

    with ExitStack() as stack:
        entries = {}
        for shard, names in assigned.items():
            stream = stack.enter_context((_root() / shard).open("rb"))
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["shards"][shard]:
                raise ValueError("SHA-256 incorrecto en fragmento de Qwen 14B.")
            entries.update(_entries(stream, names))
        yield _Store(entries)
