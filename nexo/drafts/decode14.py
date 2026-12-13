"""Offline greedy predictions on C, from verified B activations and a local LoRA."""
import gc
import hashlib
import io
import json
import re
import threading
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from nexo.pipeline.large import QWEN14
from nexo.weights import ROOT
from . import finetune as ft, shard14, stream14, train14

RUNS = ROOT / "runs"
MAX_BUDGET = 6500 << 20
GROUP = 2
PROJECTION_ROWS = 2048
MAX_POSITIONS = 17
_LOCK = threading.Lock()


def _checkpoint(directory, manifest_sha256):
    directory = Path(directory).absolute()
    if (RUNS not in directory.parents or directory.resolve(strict=True) != directory
            or not isinstance(manifest_sha256, str) or not re.fullmatch("[a-f0-9]{64}", manifest_sha256)):
        raise ValueError("Se requiere un adaptador verificado en runs/.")
    for name, limit in ((train14.CONFIG, 64_000), (train14.ADAPTER, 8 << 20)):
        file = directory / name
        if file.is_symlink() or not file.is_file() or file.stat().st_size > limit:
            raise ValueError("Archivo de adaptador incompatible.")
    manifest = train14.verify_checkpoint(directory, manifest_sha256)
    steps = manifest.get("steps")
    if (manifest.get("stage") != 2 or manifest.get("dtype") != "bfloat16"
            or type(steps) is not int or not 1 <= steps <= 64):
        raise ValueError("Manifiesto de etapa C inválido.")
    config = (directory / train14.CONFIG).read_bytes()
    raw = (directory / train14.ADAPTER).read_bytes()
    expected = dict(ft._config(steps), model=QWEN14["model"], revision=shard14.REVISION)
    if (hashlib.sha256(config).hexdigest() != manifest["config_sha256"]
            or hashlib.sha256(raw).hexdigest() != manifest["adapter_sha256"]
            or json.loads(config) != expected):
        raise ValueError("Configuración LoRA incompatible.")
    return raw


def _budget(requested):
    import mlx.core as mx

    device = mx.device_info()
    available, _ = stream14._memory()
    budget = min(requested, MAX_BUDGET, available, int(device["memory_size"]),
                 int(device["max_recommended_working_set_size"]), int(mx.get_memory_limit())) - train14.RESERVE
    cuts = shard14.CUTS
    block = shard14.stage_bytes(shard14.WEIGHTS, 1) // (cuts[2] - cuts[1])
    # Projection follows layer release. Allow for the input words, BF16 and FP32 copies.
    resident = max(block + (128 << 20), 8 * min(PROJECTION_ROWS, shard14.VOCAB) * shard14.WIDTH)
    if int(mx.get_active_memory()) + resident > budget:
        raise MemoryError("Memoria insuficiente para decodificar en la etapa C.")
    return budget


def _check_peak(budget):
    import mlx.core as mx

    if not 0 <= int(mx.get_peak_memory()) <= budget:
        raise MemoryError("El pico de decodificación excedió el presupuesto de la etapa C.")


def _argmax_many(last, entry, budget):
    """Read each BF16 tile once and retain one best token per position."""
    import mlx.core as mx

    stream, offset, shape = entry
    if (last.ndim != 2 or not 1 <= last.shape[0] <= MAX_POSITIONS or last.shape[1] != shard14.WIDTH
            or shape != (shard14.VOCAB, shard14.WIDTH)):
        raise ValueError("Proyección final incompatible.")
    stream.seek(offset)
    positions = last.astype(mx.float32)
    best = np.full(last.shape[0], -np.inf, dtype=np.float32)
    tokens = np.zeros(last.shape[0], dtype=np.int32)
    rows = np.arange(last.shape[0])
    for lo in range(0, shard14.VOCAB, PROJECTION_ROWS):
        hi = min(lo + PROJECTION_ROWS, shard14.VOCAB)
        count = (hi - lo) * shard14.WIDTH
        words = np.fromfile(stream, dtype="<u2", count=count)
        if words.size != count:
            raise ValueError("Proyección final truncada.")
        weight = mx.array(words.reshape(hi - lo, shard14.WIDTH)).view(mx.bfloat16).astype(mx.float32)
        # Use the same FP32 matrix-vector reduction for one position or many.
        logits = np.asarray(mx.stack([weight @ vector for vector in positions]))
        del weight, words
        _check_peak(budget)
        if not np.isfinite(logits).all():
            raise FloatingPointError("Logits no finitos.")
        local = np.argmax(logits, axis=1)
        scores = logits[rows, local]
        # Tied scores keep the earliest vocabulary ID, including across tiles.
        improved = scores > best
        best[improved] = scores[improved]
        tokens[improved] = lo + local[improved]
    return tokens.tolist()


def _argmax(last, entry, budget):
    if last.shape != (shard14.WIDTH,):
        raise ValueError("Proyección final incompatible.")
    return _argmax_many(last[None, :], entry, budget)[0]


def _last_stage(config, entries, count):
    """Load exactly one transformer and RMSNorm, without allocating the vocabulary head."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock

    class Last(nn.Module):
        def __call__(self, x):
            hidden = x.astype(mx.bfloat16)
            hidden = self.layers[-1](hidden, create_attention_mask(hidden))
            return self.norm(hidden[:, -count:])

    class Stage(nn.Module):
        @property
        def layers(self):
            return self.model.layers[-1:]

    args = ModelArgs.from_dict(config)
    stage = Stage()
    stage.model = Last()
    stage.model.layers = [None] * (shard14.CUTS[-1] - 1) + [TransformerBlock(args)]
    stage.model.norm = nn.RMSNorm(shard14.WIDTH, eps=args.rms_norm_eps)
    tensors = []
    for name, parameter in tree_flatten(stage.parameters()):
        stream, offset, shape = entries[name]
        if parameter.shape != shape:
            raise ValueError("Tensor incompatible en la última capa.")
        words = np.memmap(stream, mode="r", dtype="<u2", offset=offset, shape=shape)
        tensors.append((name, mx.array(words).view(mx.bfloat16)))
    stage.load_weights(tensors, strict=True)
    mx.eval(stage.parameters())
    return stage


def _adapted_group(hidden, params, start, stop, budget, *, final=None):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model = (_last_stage(*final) if final is not None
             else shard14.load_stage(shard14.WEIGHTS, 2, start=start, stop=stop))
    try:
        _check_peak(budget)
        model.freeze()
        linear_to_lora_layers(model, stop - start, ft.LORA)
        trainable = dict(tree_flatten(model.trainable_parameters()))
        prefixes = tuple(f"model.layers.{i}." for i in range(start, stop))
        subset = {name: value for name, value in params.items() if name.startswith(prefixes)}
        ft._restore(model, trainable, subset)
        model.eval()
        _check_peak(budget)
        output = model.model(mx.array(hidden))
        result = np.array(output.astype(mx.float32))
        if not np.isfinite(result).all():
            raise FloatingPointError("Activaciones LoRA no finitas.")
        return result
    finally:
        del model


def _decode(hidden, raw, budget, count):
    import mlx.core as mx

    end = shard14.CUTS[-1]
    start = end - ft.LAYERS
    expected = {f"model.layers.{i}.{key}.lora_{leaf}" for i in range(start, end)
                for key in ft.LORA["keys"] for leaf in ("a", "b")}
    params = mx.load(io.BytesIO(raw), format="safetensors")
    if (params.keys() != expected or any(v.dtype != mx.float32 or not mx.all(mx.isfinite(v)).item()
                                         for v in params.values())):
        raise ValueError("Tensores LoRA inválidos.")
    _check_peak(budget)
    block = shard14.stage_bytes(shard14.WEIGHTS, 1) // (shard14.CUTS[2] - shard14.CUTS[1])
    size = GROUP if budget >= GROUP * block + (128 << 20) else 1
    x, = shard14.blocked_forward(shard14.WEIGHTS, 2, [hidden], size, stop=start)
    _check_peak(budget)
    if (not isinstance(x, np.ndarray) or x.shape != hidden.shape or x.dtype != np.float32
            or not np.isfinite(x).all()):
        raise ValueError("Activaciones intermedias inválidas.")
    for lo in range(start, end - 1, size):
        x = _adapted_group(x, params, lo, min(lo + size, end - 1), budget)
        _check_peak(budget)
        gc.collect()
        mx.clear_cache()
    with shard14._reader(shard14.WEIGHTS, 2) as (config, entries):
        x = _adapted_group(x, params, end - 1, end, budget, final=(config, entries, count))
        _check_peak(budget)
        gc.collect()
        mx.clear_cache()
        if x.shape != (1, count, shard14.WIDTH):
            raise ValueError("Posiciones finales incompatibles.")
        entry = entries["lm_head.weight"]
        if count == 1:
            return [_argmax(mx.array(x[0, -1]), entry, budget)]
        return _argmax_many(mx.array(x[0]), entry, budget)


def next_tokens(hidden, adapter_dir, manifest_sha256, budget_bytes, count) -> list[int]:
    """Score the final count input positions in order, each predicting its successor."""
    if (not isinstance(hidden, np.ndarray) or hidden.dtype != np.float32 or hidden.ndim != 3
            or hidden.shape[0] != 1 or hidden.shape[2] != shard14.WIDTH
            or not 1 <= hidden.shape[1] <= shard14.MAX_TOKENS or not np.isfinite(hidden).all()):
        raise ValueError("Activaciones de la etapa B inválidas.")
    if type(count) is not int or not 1 <= count <= min(MAX_POSITIONS, hidden.shape[1]):
        raise ValueError("Indicá entre 1 y 17 posiciones presentes en la secuencia.")
    if type(budget_bytes) is not int or budget_bytes < 1:
        raise ValueError("Indicá un presupuesto positivo en bytes.")
    with _LOCK, ExitStack() as cleanup:
        raw = _checkpoint(adapter_dir, manifest_sha256)
        import mlx.core as mx

        budget = _budget(budget_bytes)
        cleanup.callback(mx.set_memory_limit, mx.set_memory_limit(budget))
        cleanup.callback(mx.set_cache_limit, mx.set_cache_limit(16 << 20))
        cleanup.callback(mx.clear_cache)
        cleanup.callback(gc.collect)
        mx.clear_cache()
        mx.reset_peak_memory()
        result = _decode(hidden, raw, budget, count)
        _check_peak(budget)
        return result


def next_token(hidden, adapter_dir, manifest_sha256, budget_bytes) -> int:
    """Return one vocabulary ID for the final input position."""
    return next_tokens(hidden, adapter_dir, manifest_sha256, budget_bytes, 1)[0]
