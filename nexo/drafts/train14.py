"""Offline LoRA on stage C of Qwen2.5-14B, given frozen A+B activations."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from nexo.pipeline.large import QWEN14
from . import finetune as ft, shard14
from .weights import digest

RESERVE = 1 << 30
ADAPTER = "adapters.safetensors"
CONFIG = "adapter_config.json"
MANIFEST = "manifest.json"


def _validate(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Se requieren ejemplos de entrenamiento y validación.")
    for row in rows:
        if not isinstance(row, tuple) or len(row) != 2:
            raise ValueError("Ejemplo de Qwen 14B inválido.")
        x, labels = row
        if (not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 3
                or x.shape[0] != 1 or x.shape[2] != shard14.WIDTH
                or not 1 <= x.shape[1] <= shard14.MAX_TOKENS or not np.isfinite(x).all()):
            raise ValueError("Activaciones de Qwen 14B inválidas.")
        if (not isinstance(labels, list) or not 1 <= len(labels) <= x.shape[1]
                or any(type(t) is not int or not 0 <= t < shard14.VOCAB for t in labels)):
            raise ValueError("Etiquetas de Qwen 14B inválidas.")


def limits(budget_bytes, block_layers=0):
    """Inspect pinned metadata and the local device before loading any tensors."""
    if type(budget_bytes) is not int or budget_bytes < 1:
        raise ValueError("Indicá un presupuesto positivo en bytes.")
    if type(block_layers) is not int or not 0 <= block_layers <= 8:
        raise ValueError("Usá entre 1 y 8 capas por bloque o 0 para la etapa completa.")
    size = shard14.stage_bytes(shard14.WEIGHTS, 2)
    resident = shard14.resident_bytes(shard14.WEIGHTS, 2, block_layers) if block_layers else size
    import mlx.core as mx

    device = mx.device_info()
    physical = int(device["memory_size"])
    recommended = int(device["max_recommended_working_set_size"])
    budget = min(budget_bytes, physical, recommended, int(mx.get_memory_limit()))
    if budget < resident + RESERVE:
        minimum = math.ceil((resident + RESERVE) / (1 << 20))
        raise ValueError(f"La etapa 2 necesita al menos {minimum} MiB.")
    return dict(budget_bytes=budget, weights_bytes=size, resident_bytes=resident,
                block_layers=block_layers, reserve_bytes=RESERVE,
                physical_bytes=physical, recommended_bytes=recommended)


def _loss(model, inputs, targets):
    import mlx.core as mx

    # The last prompt position predicts the first reply token. The untied
    # vocabulary projection only needs that position through the EOS target.
    hidden = model.model(inputs)
    logits = model.lm_head(hidden[:, -targets.shape[1]:])
    # The fused Metal kernel accumulates in FP32. The CPU fallback needs a cast.
    if mx.default_device() == mx.cpu:
        logits = logits.astype(mx.float32)
    return mx.fast.cross_entropy(logits, targets).mean()


def _fit(train, valid, steps, stage, budget, report, block_layers):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    def check_memory():
        # MLX's allocator limit is advisory. Fail closed even on a transient peak.
        peak = int(mx.get_peak_memory())
        if not 0 <= peak <= budget:
            raise MemoryError("Pico de memoria fuera del presupuesto de la etapa 2.")
        return peak

    start = shard14.CUTS[-1] - ft.LAYERS
    if block_layers:
        # Frozen layers need one pass over both splits. Keep their order and
        # reconnect every activation to its original completion-only labels.
        rows = train + valid
        hidden = shard14.blocked_forward(shard14.WEIGHTS, 2, [x for x, _ in rows],
                                         block_layers, stop=start)
        check_memory()
        if (not isinstance(hidden, list) or len(hidden) != len(rows)
                or any(not isinstance(y, np.ndarray) or y.shape != x.shape
                       for y, (x, _) in zip(hidden, rows))):
            raise ValueError("Activaciones incompatibles tras los bloques de la etapa 2.")
        features = [(y, labels) for y, (_, labels) in zip(hidden, rows)]
        _validate(features)
        train, valid = features[:len(train)], features[len(train):]
        gc.collect()
        mx.clear_cache()
        model = shard14.load_stage(shard14.WEIGHTS, 2, start=start)
    else:
        model = shard14.load_stage(shard14.WEIGHTS, 2)
    check_memory()
    mx.random.seed(ft.SEED)
    model.freeze()
    linear_to_lora_layers(model, ft.LAYERS, ft.LORA)
    expected = {f"model.layers.{i}.{key}.lora_{leaf}"
                for i in range(start, shard14.CUTS[-1])
                for key in ft.LORA["keys"] for leaf in ("a", "b")}

    def adapters():
        params = dict(tree_flatten(model.trainable_parameters()))
        if params.keys() != expected:
            raise ValueError("Parámetros LoRA inesperados en la etapa 2.")
        return params

    initial = {key: np.array(v) for key, v in adapters().items()}
    check_memory()

    def batch(row):
        return mx.array(row[0], dtype=mx.bfloat16), mx.array([row[1]], dtype=mx.int32)

    def validate():
        model.eval()
        total = 0.0
        for row in valid:
            value = _loss(model, *batch(row)).item()
            check_memory()
            if not math.isfinite(value):
                raise FloatingPointError("Pérdida de validación no finita.")
            total += value * len(row[1])
        return total / sum(len(labels) for _, labels in valid)

    before = validate()
    model.train()
    optimizer = optim.Adam(learning_rate=1e-4)
    update = nn.value_and_grad(model, lambda x, y: _loss(model, x, y))
    rng = random.Random(ft.SEED)
    order = train.copy()
    trained_tokens = 0
    for step in range(steps):
        index = step % len(order)
        if index == 0:
            rng.shuffle(order)
        value, grads = update(*batch(order[index]))
        optimizer.update(model, grads)
        mx.eval(value, model.trainable_parameters(), optimizer.state)
        check_memory()
        if not math.isfinite(value.item()):
            raise FloatingPointError("Pérdida de entrenamiento no finita.")
        trained_tokens += len(order[index][1])
        if report is not None:
            report(step + 1)
    after = validate()
    params = adapters()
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
                active_bytes=int(mx.get_active_memory()), peak_bytes=check_memory())


def verify_checkpoint(output, manifest_sha256):
    """Check the manifest against an independent digest, then both MLX files."""
    output = Path(output)
    path = output / MANIFEST
    if output.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 64_000:
        raise ValueError("Falta el manifiesto del adaptador de Qwen 14B.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("SHA-256 incorrecto en el manifiesto de Qwen 14B.")
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("model") != QWEN14["model"]
            or manifest.get("revision") != shard14.REVISION
            or digest(output / CONFIG) != manifest.get("config_sha256")
            or digest(output / ADAPTER) != manifest.get("adapter_sha256")):
        raise ValueError("El adaptador de Qwen 14B no coincide con el manifiesto.")
    return manifest


def tune(train, valid, steps, output, budget_bytes, report=None, *, block_layers=0):
    """Train and atomically publish a private MLX adapter in a new directory."""
    if type(steps) is not int or not 1 <= steps <= 64:
        raise ValueError("Usá entre 1 y 64 pasos para el ajuste de Qwen 14B.")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("El destino del adaptador ya existe.")
    _validate(train)
    _validate(valid)
    memory = limits(budget_bytes, block_layers)
    import mlx.core as mx

    # A resident generator or prefix would otherwise compete for the same RAM.
    if mx.get_active_memory() + memory["resident_bytes"] > memory["budget_bytes"]:
        raise MemoryError("Liberá la memoria de los otros modelos antes del ajuste.")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        with ExitStack() as cleanup:
            cleanup.callback(mx.set_memory_limit, mx.set_memory_limit(memory["budget_bytes"]))
            cleanup.callback(mx.set_cache_limit, mx.set_cache_limit(96 << 20))
            cleanup.callback(mx.clear_cache)
            cleanup.callback(gc.collect)
            mx.clear_cache()
            mx.reset_peak_memory()
            metrics = _fit(train, valid, steps, stage, memory["budget_bytes"], report, block_layers)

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
