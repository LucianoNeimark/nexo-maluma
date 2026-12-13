"""Opt-in, disk-backed Qwen2.5-14B stage C training.

Keep only adapter parameters, Adam state and group inputs between passes. Replay
groups in reverse for exact vector-Jacobian products. The vocabulary projection
is untied and frozen: read it twice, first for logits and then for dHidden.
"""
from __future__ import annotations

import gc
import json
import math
import random
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from nexo.pipeline.large import QWEN14
from . import finetune as ft, shard14, train14
from .train14 import ADAPTER, CONFIG, MANIFEST, RESERVE, verify_checkpoint
from .weights import digest

HEAD_ROWS = 4096
MAX_WEIGHTS = 1300 << 20
STOP = shard14.CUTS[-1]
START = STOP - ft.LAYERS


def limits(budget_bytes, block_layers=2):
    """Choose at most two layers, accounting for an independent streamed head."""
    if type(budget_bytes) is not int or budget_bytes < 1:
        raise ValueError("Indicá un presupuesto positivo en bytes.")
    if type(block_layers) is not int or not 0 <= block_layers <= 8:
        raise ValueError("Usá entre 1 y 8 capas por bloque o 0 para selección automática.")
    size = shard14.stage_bytes(shard14.WEIGHTS, 2)
    block = shard14.stage_bytes(shard14.WEIGHTS, 1) // (shard14.CUTS[2] - shard14.CUTS[1])
    norm = 2 * shard14.WIDTH
    tile = norm * min(HEAD_ROWS, shard14.VOCAB)
    import mlx.core as mx

    device = mx.device_info()
    physical = int(device["memory_size"])
    recommended = int(device["max_recommended_working_set_size"])
    budget = min(budget_bytes, physical, recommended, int(mx.get_memory_limit()))
    for group in range(min(2, block_layers or 2), 0, -1):
        resident = max(group * block + norm, tile)
        if resident <= MAX_WEIGHTS and budget >= resident + RESERVE:
            return dict(budget_bytes=budget, weights_bytes=size, resident_bytes=resident,
                        block_layers=group, reserve_bytes=RESERVE, head_rows=HEAD_ROWS,
                        physical_bytes=physical, recommended_bytes=recommended)
    minimum = math.ceil((resident + RESERVE) / (1 << 20))
    raise ValueError(f"La etapa 2 por grupos necesita al menos {minimum} MiB.")


def _check(budget):
    import mlx.core as mx

    peak = int(mx.get_peak_memory())
    if not 0 <= peak <= budget:
        raise MemoryError("Pico de memoria fuera del presupuesto de la etapa 2.")
    return peak


def _release(budget):
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()
    _check(budget)


def _read(entry, shape, first=0, count=None):
    """Use the already authenticated descriptor, never reopen a shard by name."""
    import mlx.core as mx

    stream, offset, actual = entry
    if actual != shape:
        raise ValueError("Dimensiones de Qwen 14B incompatibles.")
    if count is not None:
        if len(shape) != 2 or not 0 <= first < first + count <= shape[0] or count > HEAD_ROWS:
            raise ValueError("Rango inválido en la cabeza de Qwen 14B.")
        offset += 2 * first * shape[1]
        shape = (count, shape[1])
    words = np.memmap(stream, mode="r", dtype="<u2", offset=offset, shape=shape)
    return mx.array(words).view(mx.bfloat16)


def _keys(lo, hi):
    return {f"model.layers.{i}.{key}.lora_{leaf}" for i in range(lo, hi)
            for key in ft.LORA["keys"] for leaf in ("a", "b")}


def _stage(lo, layers):
    """Preserve the absolute names expected by MLX-LM and decode14."""
    import mlx.nn as nn

    class Stage(nn.Module):
        @property
        def layers(self):
            return self.model.layers[lo:]

    stage = Stage()
    stage.model = nn.Module()
    stage.model.layers = [None] * lo + layers
    return stage


def _initial(entries):
    """Seed all eight projections together, as in train14, before any replay.

    Only the LoRA leaves of this shape-only scaffold are ever evaluated. Building
    full TransformerBlocks between projections would disturb the random stream.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    if ft.LAYERS != 4 or ft.LORA["dropout"] != 0 or len(_keys(START, STOP)) != 16:
        raise ValueError("La recomputación requiere las cuatro capas LoRA sin dropout.")
    layers = []
    for i in range(START, STOP):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        for key in ft.LORA["keys"]:
            out_dim, in_dim = entries[f"model.layers.{i}.{key}.weight"][2]
            setattr(layer.self_attn, key.split(".")[1], nn.Linear(in_dim, out_dim))
        layers.append(layer)
    model = _stage(START, layers)
    model.freeze()
    mx.random.seed(ft.SEED)
    linear_to_lora_layers(model, ft.LAYERS, ft.LORA)
    params = dict(tree_flatten(model.trainable_parameters()))
    if params.keys() != _keys(START, STOP):
        raise ValueError("Parámetros LoRA inesperados en la etapa 2.")
    mx.eval(params)
    return params


def _load_group(config, entries, lo, hi, params):
    """Load only the requested frozen blocks and, on the last group, the norm."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock
    from mlx_lm.tuner.utils import linear_to_lora_layers

    if not START <= lo < hi <= STOP or hi - lo > 2:
        raise ValueError("Grupo LoRA de Qwen 14B inválido.")
    args = ModelArgs.from_dict(config)
    prefixes = tuple(f"model.layers.{i}." for i in range(lo, hi))
    pending = {k: v for k, v in entries.items() if k.startswith(prefixes)
               or (hi == STOP and k == "model.norm.weight")}

    def load(module, prefix):
        weights = [(key, _read(pending.pop(prefix + key), param.shape))
                   for key, param in tree_flatten(module.parameters())]
        module.load_weights(weights, strict=True)
        mx.eval(module.parameters())
        return module

    group = _stage(lo, [load(TransformerBlock(args), f"model.layers.{i}.") for i in range(lo, hi)])
    if hi == STOP:
        group.model.norm = load(nn.RMSNorm(shard14.WIDTH, eps=args.rms_norm_eps), "model.norm.")
    if pending:
        raise ValueError("Sobran tensores en el grupo de Qwen 14B.")
    group.freeze()
    linear_to_lora_layers(group, hi - lo, ft.LORA)
    ft._restore(group, dict(tree_flatten(group.trainable_parameters())),
                {key: params[key] for key in _keys(lo, hi)})
    return group


def _forward(group, x, length):
    from mlx_lm.models.base import create_attention_mask

    mask = create_attention_mask(x)
    for layer in group.layers:
        x = layer(x, mask)
    return group.model.norm(x[:, :length]) if "norm" in group.model else x


def _backward(group, x, length, dh):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    keys, leaves = zip(*tree_flatten(group.trainable_parameters()))

    def replay(hidden, *weights):
        group.update(tree_unflatten(list(zip(keys, weights, strict=True))))
        return _forward(group, hidden, length)

    _, gradients = mx.vjp(replay, [x, *leaves], [dh])
    mx.eval(gradients)
    return gradients[0], dict(zip(keys, gradients[1:], strict=True))


def _head(entry, hidden, labels, training, budget):
    """Full-vocabulary softmax. Row tiles are evaluated and dropped individually."""
    import mlx.core as mx

    shape = (shard14.VOCAB, shard14.WIDTH)
    targets = mx.array([labels], dtype=mx.int32)
    x = hidden[:, -len(labels):]
    spans = [(i, min(HEAD_ROWS, shape[0] - i)) for i in range(0, shape[0], HEAD_ROWS)]
    pieces = []
    for i, count in spans:
        tile = _read(entry, shape, i, count)
        pieces.append(x @ tile.T)
        mx.eval(pieces[-1])
        del tile
        _check(budget)
    logits = mx.concatenate(pieces, axis=-1)
    mx.eval(logits)
    del pieces

    def loss(z):
        if mx.default_device() == mx.cpu:
            z = z.astype(mx.float32)
        return mx.fast.cross_entropy(z, targets).mean()

    if training:
        value, dz = mx.value_and_grad(loss)(logits)
        mx.eval(value, dz)
    else:
        value = loss(logits)
    scalar = value.item()
    del logits
    _check(budget)
    if not math.isfinite(scalar):
        raise FloatingPointError("Pérdida no finita en la etapa 2.")
    if not training:
        return scalar, None

    # Re-read rows for dHidden. Accumulate in FP32 and round once at the
    # boundary, matching the precision of the full BF16 vocabulary matmul.
    dx = mx.zeros(x.shape, dtype=mx.float32)
    for i, count in spans:
        tile = _read(entry, shape, i, count)
        dx = dx + dz[..., i:i + count].astype(mx.float32) @ tile.astype(mx.float32)
        mx.eval(dx)
        del tile
        _check(budget)
    # The last positions predict the reply. Leave earlier prompt positions zero.
    dh = mx.pad(dx.astype(hidden.dtype), [(0, 0), (hidden.shape[1] - len(labels), 0), (0, 0)])
    mx.eval(dh)
    return scalar, dh


def _example(config, entries, params, row, groups, training, budget):
    import mlx.core as mx

    features, labels = row
    length = features.shape[1]
    hidden = mx.array(features, dtype=mx.bfloat16)
    # Match the short-query Metal training workaround used by shard14.
    if training and length < 32:
        hidden = mx.pad(hidden, [(0, 0), (0, 32 - length), (0, 0)])
    inputs = []
    for lo, hi in groups:
        group = _load_group(config, entries, lo, hi, params)
        group.train(training)
        if training:
            inputs.append(hidden)
        hidden = _forward(group, hidden, length)
        mx.eval(hidden)
        del group
        _release(budget)
    value, dh = _head(entries["lm_head.weight"], hidden, labels, training, budget)
    _release(budget)
    if not training:
        return value, None

    grads = {}
    for lo, hi in reversed(groups):
        group = _load_group(config, entries, lo, hi, params)
        group.train()
        dh, local = _backward(group, inputs.pop(), length, dh)
        grads.update(local)
        del group
        _release(budget)
    if grads.keys() != params.keys():
        raise ValueError("Gradientes LoRA incompletos.")
    return value, grads


def _fit(train, valid, steps, stage, memory, report):
    import mlx.core as mx
    import mlx.optimizers as optim

    budget = memory["budget_bytes"]
    count = memory["block_layers"]
    rows = train + valid
    hidden = shard14.blocked_forward(shard14.WEIGHTS, 2, [x for x, _ in rows], count, stop=START)
    _check(budget)
    if (not isinstance(hidden, list) or len(hidden) != len(rows)
            or any(not isinstance(y, np.ndarray) or y.shape != x.shape
                   for y, (x, _) in zip(hidden, rows))):
        raise ValueError("Activaciones incompatibles tras los bloques de la etapa 2.")
    features = [(y, labels) for y, (_, labels) in zip(hidden, rows)]
    train14._validate(features)
    train, valid = features[:len(train)], features[len(train):]
    groups = [(lo, min(lo + count, STOP)) for lo in range(START, STOP, count)]
    with shard14._reader(shard14.WEIGHTS, 2) as (config, entries):
        params = _initial(entries)
        initial = {key: np.array(v) for key, v in params.items()}
        _release(budget)

        def validate():
            total = sum(_example(config, entries, params, row, groups, False, budget)[0] * len(row[1])
                        for row in valid)
            return total / sum(len(labels) for _, labels in valid)

        before = validate()
        optimizer = optim.Adam(learning_rate=1e-4)
        rng = random.Random(ft.SEED)
        trained_tokens = 0
        for step in range(steps):
            idx = step % len(train)
            if idx == 0:
                rng.shuffle(train)
            _, grads = _example(config, entries, params, train[idx], groups, True, budget)
            params = optimizer.apply_gradients(grads, params)
            mx.eval(params, optimizer.state)
            _check(budget)
            trained_tokens += len(train[idx][1])
            if report is not None:
                report(step + 1)
        after = validate()

    changed = 0
    for key, value in params.items():
        array = np.asarray(value)
        if not np.isfinite(array).all():
            raise FloatingPointError("Adaptador LoRA no finito.")
        changed += int(not np.array_equal(initial[key], array))
    if not changed:
        raise RuntimeError("El ajuste no modificó ningún tensor LoRA.")
    mx.save_safetensors(str(stage / ADAPTER), params)
    return dict(before=before, after=after, changed_tensors=changed, trained_tokens=trained_tokens,
                active_bytes=int(mx.get_active_memory()), peak_bytes=_check(budget))


def tune(train, valid, steps, output, budget_bytes, report=None, *, block_layers=0):
    """Train privately using the same checkpoint format and inputs as train14."""
    if type(steps) is not int or not 1 <= steps <= 64:
        raise ValueError("Usá entre 1 y 64 pasos para el ajuste de Qwen 14B.")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("El destino del adaptador ya existe.")
    train14._validate(train)
    train14._validate(valid)
    memory = limits(budget_bytes, block_layers)
    import mlx.core as mx

    if mx.get_active_memory() + memory["resident_bytes"] + RESERVE > memory["budget_bytes"]:
        raise MemoryError("Liberá la memoria de los otros modelos antes del ajuste.")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        with ExitStack() as cleanup:
            cleanup.callback(mx.set_memory_limit, mx.set_memory_limit(memory["budget_bytes"]))
            cleanup.callback(mx.set_cache_limit, mx.set_cache_limit(32 << 20))
            cleanup.callback(mx.clear_cache)
            cleanup.callback(gc.collect)
            mx.clear_cache()
            mx.reset_peak_memory()
            metrics = _fit(train, valid, steps, stage, memory, report)
        base = dict(model=QWEN14["model"], revision=shard14.REVISION)
        config = {**ft._config(steps), **base}
        (stage / CONFIG).write_text(json.dumps(config, indent=2), encoding="utf-8")
        metrics.update(**memory, steps=steps, train=len(train), valid=len(valid),
                       prefix_bytes=sum(x.nbytes for x, _ in train + valid),
                       adapter_sha256=digest(stage / ADAPTER), config_sha256=digest(stage / CONFIG))
        manifest = dict(**base, stage=2, dtype="bfloat16", **metrics)
        (stage / MANIFEST).write_text(json.dumps(manifest, allow_nan=False, indent=2), encoding="utf-8")
        metrics["manifest_sha256"] = digest(stage / MANIFEST)
        verify_checkpoint(stage, metrics["manifest_sha256"])
        if output.exists() or output.is_symlink():
            raise ValueError("El destino del adaptador ya existe.")
        stage.rename(output)
    return metrics
