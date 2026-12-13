"""Offline, disjoint stages of Qwen2.5-14B-Instruct for generative LoRA."""
from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from nexo.pipeline import large
from nexo.weights import ROOT

CUTS = (0, 27, 31, 48)
WIDTH = 5120
VOCAB = 152064
MAX_TOKENS = 384
WEIGHTS = ROOT / ".cache" / "qwen14-bf16"
REVISION = large.QWEN14["revision"]

# At most one local file signature per pinned LFS digest. Never persist trust.
_verified = {}


def _inventory(path: Path, index: int):
    if type(index) is not int or not 0 <= index < 3:
        raise ValueError("Etapa de Qwen 14B inválida.")
    metadata = (path / "config.json", path / "model.safetensors.index.json")
    if path.is_symlink() or any(p.is_symlink() or not p.is_file() for p in metadata):
        raise ValueError("Faltan los metadatos locales de Qwen 14B.")
    config, inventory = large.metadata(*metadata)
    if (config["model_type"] != "qwen2" or config["num_hidden_layers"] != CUTS[-1]
            or config["hidden_size"] != WIDTH or config["vocab_size"] != VOCAB):
        raise ValueError("Configuración incompatible con las etapas de Qwen 14B.")
    embedding, norm, block = large.geometry(config, inventory)
    size = (CUTS[index + 1] - CUTS[index]) * block
    # The untied generative head has the same shape as the input table.
    size += (embedding, 0, norm + embedding)[index]
    return config, inventory["weight_map"], size


def stage_bytes(path: Path, index: int) -> int:
    """Exact BF16 parameter bytes, using only the two pinned metadata files."""
    return _inventory(Path(path), index)[2]


def _signature(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def _reader(path: Path, index: int):
    config, mapping, _ = _inventory(path, index)
    prefixes = tuple(f"model.layers.{i}." for i in range(CUTS[index], CUTS[index + 1]))
    extra = ({"model.embed_tokens.weight"}, set(), {"model.norm.weight", "lm_head.weight"})[index]
    assigned = {}
    for name, shard in mapping.items():
        if name in extra or name.startswith(prefixes):
            assigned.setdefault(shard, []).append(name)

    # Edge shards contain tensors for two stages. Verify complete files, then
    # read only this stage's ranges through the very same descriptors.
    with ExitStack() as stack:
        entries, signatures = {}, {}
        for shard, names in assigned.items():
            file = path / shard
            if file.is_symlink() or not file.is_file():
                raise ValueError("Falta un fragmento local de Qwen 14B.")
            stream = stack.enter_context(file.open("rb"))
            signature = signatures[stream] = _signature(stream)
            expected = large.SHARDS[shard]
            if _verified.get(expected) != signature:
                if (hashlib.file_digest(stream, "sha256").hexdigest() != expected
                        or _signature(stream) != signature):
                    raise ValueError("SHA-256 incorrecto en fragmento de Qwen 14B.")
                _verified[expected] = signature
            stream.seek(0)
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 1 << 20:
                raise ValueError("Cabecera de Qwen 14B inválida.")
            header = json.loads(stream.read(size))
            for name in names:
                spec = header[name]
                start, end = spec["data_offsets"]
                shape = tuple(spec["shape"])
                if (spec["dtype"] != "BF16" or end - start != 2 * math.prod(shape)
                        or start < 0 or 8 + size + end > signature[2]):
                    raise ValueError("Tensor BF16 incompatible con Qwen 14B.")
                entries[name] = (stream, 8 + size + start, shape)
        yield config, entries
        if any(_signature(stream) != sig for stream, sig in signatures.items()):
            raise ValueError("Los pesos de Qwen 14B cambiaron durante la lectura.")


def verify_stage(path: Path, index: int) -> None:
    """Verify this stage without importing MLX or allocating model parameters."""
    with _reader(Path(path), index):
        pass


def resident_bytes(path: Path, index: int, block_layers: int) -> int:
    """Maximum simultaneously resident BF16 weights, excluding activations."""
    if type(block_layers) is not int or not 1 <= block_layers <= 8 or index not in (0, 2):
        raise ValueError("Usá grupos de 1 a 8 capas en A o C.")
    config, weights, _ = _inventory(Path(path), index)
    # The input table belongs to the first group on A. On C the independent
    # head, norm and trainable suffix load only after all earlier groups.
    embedding = config["vocab_size"] * config["hidden_size"] * 2
    block = stage_bytes(path, 1) // (CUTS[2] - CUTS[1])
    if index == 0:
        return embedding + block_layers * block
    from .finetune import LAYERS
    return max(block_layers * block, LAYERS * block + embedding + config["hidden_size"] * 2)


def load_stage(path: Path, index: int, *, start=None, stop=None):
    """Return a frozen MLX stage with absolute layer numbers for LoRA."""
    with _reader(Path(path), index) as (config, entries):
        import mlx.core as mx

        lo, hi = CUTS[index:index + 2]
        start = lo if start is None else start
        stop = hi if stop is None else stop
        if type(start) is not int or type(stop) is not int or not lo <= start < stop <= hi:
            raise ValueError("Grupo de capas fuera de la etapa.")
        prefixes = tuple(f"model.layers.{i}." for i in range(start, stop))
        entries = {k: v for k, v in entries.items() if k.startswith(prefixes)
                   or (start == 0 and k == "model.embed_tokens.weight")
                   or (stop == CUTS[-1] and k in {"model.norm.weight", "lm_head.weight"})}

        def read(name, shape):
            stream, offset, actual = entries.pop(name)
            if actual != shape:
                raise ValueError("Dimensiones de Qwen 14B incompatibles.")
            # NumPy has no BF16 dtype. Preserve the exact 16-bit words.
            words = np.memmap(stream, mode="r", dtype="<u2", offset=offset, shape=shape)
            return mx.array(words).view(mx.bfloat16)

        stage = _build_stage(config, index, read, start=start, stop=stop)
        if entries:
            raise ValueError("Sobran tensores en la etapa de Qwen 14B.")
        return stage


def _build_stage(config, index, read, *, start=None, stop=None):
    """Install verified BF16 tensors one block at a time, before evaluating MLX."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock

    args = ModelArgs.from_dict(config)
    start = CUTS[index] if start is None else start
    stop = CUTS[index + 1] if stop is None else stop
    final = stop == CUTS[-1]

    def load_part(module, prefix):
        weights = [(key, read(prefix + key, param.shape))
                   for key, param in tree_flatten(module.parameters())]
        module.load_weights(weights, strict=True)
        mx.eval(module.parameters())
        return module

    class Blocks(nn.Module):
        def __call__(self, x):
            hidden = self.embed_tokens(x) if start == 0 else x.astype(mx.bfloat16)
            length = hidden.shape[1]
            # Short-query Metal attention lacks the logsumexp for training.
            if self.training and final and length < 32:
                hidden = mx.pad(hidden, [(0, 0), (0, 32 - length), (0, 0)])
            mask = create_attention_mask(hidden)
            for layer in self.layers[start:]:
                hidden = layer(hidden, mask)
            return self.norm(hidden[:, :length]) if final else hidden

    class Stage(nn.Module):
        @property
        def layers(self):
            return self.model.layers[start:]

    stage = Stage()
    stage.model = Blocks()
    # Load the largest table first to leave room for temporary buffers.
    if start == 0:
        stage.model.embed_tokens = load_part(nn.Embedding(VOCAB, WIDTH), "model.embed_tokens.")
    if final:
        stage.lm_head = load_part(nn.Linear(WIDTH, VOCAB, bias=False), "lm_head.")
        stage.model.norm = load_part(nn.RMSNorm(WIDTH, eps=args.rms_norm_eps), "model.norm.")
    # MLX unflattens numeric adapter keys to lists indexed by absolute ID.
    stage.model.layers = [None] * start + [
        load_part(TransformerBlock(args), f"model.layers.{i}.") for i in range(start, stop)
    ]
    stage.freeze()
    stage.eval()
    return stage


def blocked_forward(path, index, rows, block_layers, stop):
    """Materialize one group at a time, sharing its weights across the rows."""
    import gc
    import mlx.core as mx

    if (type(index) is not int or index not in (0, 2) or type(stop) is not int
            or not CUTS[index] < stop <= CUTS[index + 1] or stop == CUTS[-1]
            or type(block_layers) is not int or not 1 <= block_layers <= 8 or not rows):
        raise ValueError("Agrupación de capas inválida.")
    for lo in range(CUTS[index], stop, block_layers):
        fragment = load_stage(path, index, start=lo, stop=min(stop, lo + block_layers))
        rows = [np.array(fragment.model(mx.array(x)).astype(mx.float32)) for x in rows]
        del fragment
        gc.collect()
        mx.clear_cache()
        if not all(np.isfinite(x).all() for x in rows):
            raise FloatingPointError("Activaciones no finitas.")
    return rows


class FrozenStage:
    """Bounded, forward-only prefix with lossless BF16 to FP32 transport."""

    def __init__(self, path: Path, index: int, *, stream_budget: int | None = None,
                 block_layers: int = 0):
        if type(index) is not int or index not in (0, 1):
            raise ValueError("Etapa congelada inválida.")
        self.index = index
        self.block_layers = block_layers
        if type(block_layers) is not int or not 0 <= block_layers <= 8:
            raise ValueError("Agrupación de capas inválida.")
        if block_layers:
            if index != 0 or stream_budget is not None:
                raise ValueError("La carga por bloques del nodo requiere la etapa 0 desde disco.")
            self.path = path
        elif stream_budget is None:
            self.model = load_stage(path, index)
        elif index == 1:
            from .stream14 import load_middle
            self.model = load_middle(path, stream_budget)
        else:
            raise ValueError("La carga por HTTPS requiere la etapa 1.")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if (not isinstance(x, np.ndarray) or x.ndim < 2 or x.shape[0] != 1
                or not 1 <= x.shape[1] <= MAX_TOKENS):
            raise ValueError("Se requiere una sola secuencia de longitud válida.")
        if self.index == 0:
            if x.ndim != 2 or x.dtype != np.int32 or x.min() < 0 or x.max() >= VOCAB:
                raise ValueError("Tokens de entrada inválidos.")
        elif (x.ndim != 3 or x.shape[2] != WIDTH or x.dtype != np.float32
              or not np.isfinite(x).all()):
            raise ValueError("Activaciones de entrada inválidas.")

        import mlx.core as mx

        if self.block_layers:
            return blocked_forward(self.path, self.index, [x], self.block_layers, CUTS[1])[0]
        result = np.array(self.model.model(mx.array(x)).astype(mx.float32))
        if not np.isfinite(result).all():
            raise FloatingPointError("Activaciones no finitas.")
        return result
