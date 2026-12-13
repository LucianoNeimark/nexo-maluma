"""CPU-only state migration and adapter export for the pinned Nexo 0.5B pipeline."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save

from nexo.pipeline import checkpoint, manifest
from nexo.pipeline.profile import MVP, profile
from nexo.pipeline.runtime import require
from nexo.pipeline.tasks import LABELS

_VECTORS = ("b", "m", "v")
_SCALARS = ("lr", "step", "seed")
_LAYERS = 24


def _check_cuts(cuts):
    if not isinstance(cuts, list) or not cuts or cuts[-1] != _LAYERS or profile(cuts) != MVP:
        raise ValueError("Expected contiguous Nexo Qwen 0.5B cuts")


def _validate(saved):
    require(isinstance(saved, checkpoint.Checkpoint) and isinstance(saved.plan, dict))
    cuts = saved.plan.get("cuts")
    _check_cuts(cuts)
    step = saved.plan.get("step")
    require(type(step) is int and 0 < step < 2**31)
    require(isinstance(saved.states, list) and len(saved.states) == len(cuts) - 1)
    for i, state in enumerate(saved.states):
        require(isinstance(state, dict))
        checkpoint.validate_state(state, cuts, i, step)


def state_digest(saved: checkpoint.Checkpoint) -> str:
    """Compare exact FP32 model and Adam state independently of placement and run ID.

    Each field has a fixed size in this profile. Concatenate stages *within* each
    field and hash the replicated scalars only once. No model file reads here.
    """
    _validate(saved)
    digest = hashlib.sha256()
    for key in _VECTORS:
        for state in saved.states:
            digest.update(state[key].tobytes())
    for key in _SCALARS:
        digest.update(saved.states[0][key].tobytes())
    return digest.hexdigest()


def _body(plan, inventory, history, states):
    parts = [checkpoint.part(plan, i, state) for i, state in enumerate(states)]
    return checkpoint.assemble(plan, inventory, history, parts)


def _verified(saved):
    # Reconstruct the exact committed bytes using the pinned local inventory.
    # A stale plan, altered tensor or wrong base must fail before migration.
    _validate(saved)
    inventory = manifest.build(saved.plan["cuts"])
    payload = _body(saved.plan, inventory, saved.history, saved.states)
    return checkpoint.decode(payload, saved.key)


def repartition(saved: checkpoint.Checkpoint, cuts: list[int]) -> checkpoint.Checkpoint:
    """Repack one existing barrier in memory. Never publish an extra training step.

    The returned key describes an in-memory layout, not a durable checkpoint.
    Keep the last confirmed key until the next successful Pipeline.commit.
    """
    _check_cuts(cuts)
    source = _verified(saved)
    if cuts == source.plan["cuts"]:
        return source
    inventory = manifest.build(cuts)
    plan = dict(source.plan, cuts=list(cuts), base=checkpoint.fingerprint(inventory))
    full = {k: np.concatenate([s[k] for s in source.states]) for k in _VECTORS}
    width = MVP.adapter_per_layer
    states = []
    for start, end in zip(cuts, cuts[1:]):
        part = {k: v[start * width:end * width] for k, v in full.items()}
        part.update({k: source.states[0][k] for k in _SCALARS})
        states.append(part)
    body = _body(plan, inventory, source.history, states)
    result = checkpoint.decode(body, checkpoint.sha(body))
    require(state_digest(result) == state_digest(source))
    return result


def export_adapter(saved: checkpoint.Checkpoint, path: Path) -> str:
    """Write and read back all 48 Nexo LoRA B tensors, returning the file SHA-256.

    A is frozen and reproduced by the pipeline's seeded per-layer stream. This
    file is an inference artifact for Nexo, not a resumable training checkpoint.
    """
    source = _verified(saved)
    flat = np.concatenate([state["b"] for state in source.states])
    tensors = {}
    offset = 0
    # Stage._bind consumes Q then V in MLX [rank, output_dims] order.
    for layer in range(_LAYERS):
        for projection, cols in (("q_proj", MVP.hidden), ("v_proj", 128)):
            end = offset + manifest.RANK * cols
            key = f"model.layers.{layer}.self_attn.{projection}.lora_b"
            tensors[key] = flat[offset:end].reshape(manifest.RANK, cols)
            offset = end
    require(offset == flat.size)
    metadata = {
        "schema": "nexo.swarm.lora-b.v1", "base_model": manifest.MODEL,
        "revision": MVP.revision, "base_sha256": manifest.SHA256,
        "rank": str(manifest.RANK), "scale": str(manifest.SCALE), "seed": str(manifest.SEED),
        "lora_a": "nexo.pipeline.model.Stage per-layer seeded Q then V",
        "labels": json.dumps(LABELS), "head_ids": json.dumps(manifest.HEAD_IDS),
    }
    payload = save(tensors, metadata=metadata)
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".pending", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            with safe_open(str(temp), framework="numpy") as store:
                require(store.metadata() == metadata and set(store.keys()) == tensors.keys())
                for name, expected in tensors.items():
                    actual = store.get_tensor(name)
                    require(actual.shape == expected.shape and actual.dtype == expected.dtype
                            and actual.tobytes() == expected.tobytes())
            require(temp.read_bytes() == payload)
            os.link(temp, path)  # Atomic create, never overwrite a prior export.
        finally:
            temp.unlink(missing_ok=True)
    return checkpoint.sha(payload)
