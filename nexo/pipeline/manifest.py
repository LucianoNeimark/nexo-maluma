"""Verified tensor inventory. No MLX or tensor allocation in the coordinator."""
import hashlib
import json
import math

from nexo.weights import MODEL, REVISION, SHA256, WEIGHTS

from .profile import MAX_STAGES

# Pins from the same conversion as nexo.weights.SHA256. The encoder consumes
# tokenizer.json directly and uses the system/user template from this revision.
FILES = {
    "config.json": "b045e57ea90b8f1b35f89f954b176a5c1faa02bd0af2c89bcec191239d66cef4",
    "tokenizer.json": "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf",
    "tokenizer_config.json": "f7c61e32b7a17d19bf8e7037dcb74079a833e53ea9801f24008cac68458f03b7",
}
HEAD_IDS = [32, 33, 34, 35]
SEED, RANK, SCALE, RATE = 2026, 8, 12.0, 0.00015


def verify_config():
    for name, expected in FILES.items():
        with (WEIGHTS / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Revisión incompatible de {name}")
    return json.loads((WEIGHTS / "config.json").read_bytes())


def inventory(file):
    """Read bounded chunks once. Also check the header and the complete file."""
    prefix = file.read(8)
    size = int.from_bytes(prefix, "little")
    if not 1 <= size <= 1 << 20:
        raise ValueError("Cabecera de pesos inválida")
    header = file.read(size)
    file_hash = hashlib.sha256(prefix + header)
    tensors = json.loads(header)
    tensors.pop("__metadata__", None)
    cursor = 0
    for spec in sorted(tensors.values(), key=lambda t: t["data_offsets"][0]):
        start, end = spec["data_offsets"]
        width = {"F16": 2, "U32": 4}[spec["dtype"]]
        if start != cursor or end - start != math.prod(spec["shape"]) * width:
            raise ValueError("Intervalos de tensores incompatibles")
        digest = hashlib.sha256()
        while cursor < end:
            chunk = file.read(min(1 << 20, end - cursor))
            if not chunk:
                raise ValueError("Pesos truncados")
            file_hash.update(chunk)
            digest.update(chunk)
            cursor += len(chunk)
        spec.update(bytes=end - start, sha256=digest.hexdigest())
    if file.read(1) or file_hash.hexdigest() != SHA256:
        raise ValueError("Los pesos no corresponden a la revisión fijada")
    return tensors


def build(cuts: list[int]) -> dict:
    if (not isinstance(cuts, list) or not 2 <= len(cuts) <= MAX_STAGES + 1 or cuts[0] != 0 or cuts[-1] != 24
            or any(type(c) is not int for c in cuts) or cuts != sorted(set(cuts))):
        raise ValueError(f"Se requieren de 1 a {MAX_STAGES} etapas contiguas entre 0 y 24")
    config = verify_config()
    with (WEIGHTS / "model.safetensors").open("rb") as file:
        tensors = inventory(file)
    stages = [{"index": i, "from": a, "to": b - 1, "bytes": 0}
              for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
    for name, spec in tensors.items():
        if name.startswith("model.layers."):
            layer = int(name.split(".")[2])
            owner = next(s for s in stages if s["from"] <= layer <= s["to"])
        elif name.startswith("model.embed_tokens."):
            owner = stages[0]
            if len(stages) > 1:
                stages[-1]["bytes"] += len(HEAD_IDS) * spec["bytes"] // spec["shape"][0]
        else:
            owner = stages[-1]  # final RMSNorm
        spec["stage"] = owner["index"]
        owner["bytes"] += spec["bytes"]
    return {
        "schema": "nexo.split.v1", "model": MODEL, "revision": REVISION,
        "sha256": SHA256, "config_sha256": FILES["config.json"],
        "tokenizer": {name: digest for name, digest in FILES.items() if "tokenizer" in name},
        "quantization": config["quantization"], "head": {"tied": True, "rows": HEAD_IDS},
        "lora": {"seed": SEED, "rank": RANK, "scale": SCALE, "train": ["q_proj.B", "v_proj.B"]},
        "optimizer": {"name": "Adam", "lr": RATE, "bias_correction": True},
        "cuts": list(cuts), "stages": stages, "tensors": tensors,
    }
