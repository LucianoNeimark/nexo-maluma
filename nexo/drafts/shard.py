"""Three disjoint Qwen3 layer ranges for supervised LoRA on the last four.

Only the tied input/output table is shared between stages 0 and 2. Each host
verifies the local snapshot, then materializes only the tensors it uses.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import weights
from .finetune import MAX_TOKENS

CUTS = (0, 16, 32, 36)
WIDTH = 2560
VOCAB = 151936


def _load(path: Path, index: int):
    # Never treat an absent local snapshot as a model name or import its code.
    weights.verify(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if (config.get("model_type") != "qwen3" or config.get("model_file")
            or not config["tie_word_embeddings"] or config["num_hidden_layers"] != CUTS[-1]
            or config["hidden_size"] != WIDTH or config["vocab_size"] != VOCAB):
        raise ValueError("Configuración incompatible con las etapas de Qwen3.")

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.qwen3 import ModelArgs, TransformerBlock

    start, stop = CUTS[index:index + 2]
    args = ModelArgs.from_dict(config)
    quant = config["quantization"]
    # Read only this stage's ranges. Preserve BF16 words across NumPy.
    mx.set_cache_limit(96 * 1024**2)

    def read_tensor(name):
        spec = tensors[name]
        start, end = spec["data_offsets"]
        shape = spec["shape"]
        dtype = np.dtype({"BF16": "<u2", "U32": "<u4"}[spec["dtype"]])
        n = math.prod(shape)
        if start < 0 or end - start != n * dtype.itemsize:
            raise ValueError("Tensor de etapa incompatible.")
        stream.seek(8 + size + start)
        words = np.fromfile(stream, dtype=dtype, count=n)
        value = mx.array(words.reshape(shape))
        return value.view(mx.bfloat16) if spec["dtype"] == "BF16" else value

    def load_part(module, prefix):
        names = tree_flatten(module.parameters(), destination={})
        module.load_weights([(key, read_tensor(prefix + key)) for key in names], strict=True)
        mx.eval(module.parameters())
        return module

    class Blocks(nn.Module):
        def __init__(self):
            super().__init__()
            if index in (0, 2):
                self.embed_tokens = load_part(
                    nn.QuantizedEmbedding(VOCAB, WIDTH, **quant), "model.embed_tokens."
                )
            # Keep absolute names in the parameter tree, with no dummy layers.
            self.layers = {}
            for i in range(start, stop):
                layer = TransformerBlock(args)
                nn.quantize(layer, **quant)
                self.layers[str(i)] = load_part(layer, f"model.layers.{i}.")
            if index == 2:
                self.norm = load_part(nn.RMSNorm(WIDTH, eps=args.rms_norm_eps), "model.norm.")

        def __call__(self, x):
            hidden = self.embed_tokens(x) if index == 0 else x.astype(mx.bfloat16)
            mask = create_attention_mask(hidden)
            for layer in self.layers.values():
                hidden = layer(hidden, mask)
            return self.norm(hidden) if index == 2 else hidden

    class Stage(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Blocks()

        @property
        def layers(self):
            # mlx_lm.linear_to_lora_layers slices this sequence from the end.
            return list(self.model.layers.values())

    with (path / "model.safetensors").open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 1 << 20:
            raise ValueError("Cabecera del modelo inválida.")
        tensors = json.loads(stream.read(size))
        stage = Stage()
    # Drop the lazy handles for all other layers, including their file reader.
    tensors.clear()
    stage.freeze()
    stage.eval()
    return stage


class FrozenStage:
    """Forward-only stage. BF16 hidden states round-trip exactly over FP32."""

    def __init__(self, path: Path, index: int):
        if type(index) is not int or index not in (0, 1):
            raise ValueError("Etapa congelada inválida.")
        self.index = index
        self.model = _load(path, index)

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

        hidden = self.model.model(mx.array(x))
        result = np.array(hidden.astype(mx.float32))
        if not np.isfinite(result).all():
            raise FloatingPointError("Activaciones no finitas.")
        return result


def load_tail(path: Path):
    """Return blocks 32–35, final norm and tied head. Attach LoRA after loading.

    model.model accepts [1, T, 2560] MLX hidden states and casts to bfloat16.
    Adapter keys retain model.layers.32.* through model.layers.35.*.
    """
    return _load(path, 2)
