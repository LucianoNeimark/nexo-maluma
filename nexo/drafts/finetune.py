"""Offline, single-Mac supervised LoRA for the pinned Qwen3 draft generator."""
import argparse
import hashlib
import io
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

from . import weights

RUNS = weights.ROOT / "runs"
MAX_TOKENS = 2048
LAYERS = 4
LORA = {"rank": 8, "dropout": 0.0, "scale": 8.0,
        "keys": ["self_attn.q_proj", "self_attn.v_proj"]}
SEED = 42


class InputError(ValueError):
    """Safe to display without disclosing any message content."""


def _read_split(path, *, expected=None):
    if path.is_symlink() or not path.is_file():
        raise InputError(f"Falta el archivo local {path.name}.")
    rows = []
    if expected is not None:
        # Hash the exact bytes passed to the tokenizer, including for VPN jobs.
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise InputError("Los ejemplos cambiaron desde su preparación.")
        source = io.StringIO(raw.decode("utf-8"))
    else:
        source = path.open(encoding="utf-8")
    with source:
        for line, raw in enumerate(source, 1):
            try:
                messages = json.loads(raw)["messages"]
                if not isinstance(messages, list) or len(messages) != 3:
                    raise ValueError
                texts = []
                for role, message in zip(("system", "user", "assistant"), messages):
                    text = message["content"]
                    if (message["role"] != role or not isinstance(text, str)
                            or not text.strip() or "<|" in text):
                        raise ValueError
                    texts.append(text)
                rows.append(tuple(texts))
            except (ValueError, TypeError, KeyError):
                raise InputError(f"{path.name}, fila {line} inválida.") from None
    if not rows:
        raise InputError(f"{path.name} está vacío.")
    return rows


def _encode(tokenizer, rows, split):
    batches = []
    for line, (system, user, answer) in enumerate(rows, 1):
        # Match inference. Rendering the full Qwen3 chat can inject a <think>
        # block into the assistant turn, which must never become a training label.
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True, enable_thinking=False, tokenize=True,
        )
        response = tokenizer.encode(answer, add_special_tokens=False)
        if not prompt or not response:
            raise InputError(f"{split}, fila {line} sin tokens.")
        if len(prompt) + len(response) + 1 > MAX_TOKENS:
            raise InputError(f"{split}, fila {line} supera {MAX_TOKENS} tokens.")
        batches.append((prompt + response, response + [tokenizer.eos_token_id]))
    return batches


def _load(path):
    if not path.is_dir():
        raise InputError("Se necesita una carpeta de modelo local.")
    try:
        weights.verify(path)
    except ValueError:
        raise InputError("Verificá los pesos y el tokenizador de Qwen3.") from None
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    from .generator import DraftModel

    draft = DraftModel(path)
    return draft.model, draft.tokenizer


def _answer_logits(model, inputs, targets):
    # Qwen3 ties the LM head to its embedding. The last prompt token predicts
    # the first reply token. Only these positions through EOS need a vocab projection.
    hidden = model.model(inputs)
    return model.model.embed_tokens.as_linear(hidden[:, -targets.shape[1]:])


def _restore(model, trainable, initial):
    # MLX strict=True would also require all frozen base weights. Require
    # exact coverage, shape and dtype of the LoRA subset before any update.
    if (not trainable or trainable.keys() != initial.keys()
            or any(not key.endswith((".lora_a", ".lora_b"))
                   or value.shape != initial[key].shape or value.dtype != initial[key].dtype
                   for key, value in trainable.items())):
        raise InputError("Tensores LoRA incompatibles con las capas entrenables.")
    model.load_weights(list(initial.items()), strict=False)


def _train(model, train, valid, steps, output, *, report=None, initial=None):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.set_cache_limit(256 * 1024**2)
    mx.random.seed(SEED)
    model.freeze()
    linear_to_lora_layers(model, LAYERS, LORA)
    if initial is not None:
        _restore(model, dict(tree_flatten(model.trainable_parameters())),
                 {k: mx.array(v) for k, v in initial.items()})
    optimizer = optim.Adam(learning_rate=1e-4)

    def loss(inputs, targets):
        logits = _answer_logits(model, inputs, targets)
        return nn.losses.cross_entropy(logits, targets).astype(mx.float32).mean()

    def batch(row):
        # A precomputed frozen prefix already has its batch axis.
        x = (mx.array(row[0], dtype=mx.bfloat16) if getattr(row[0], "ndim", 0) == 3
             else mx.array([row[0]]))
        return x, mx.array([row[1]])

    def validate():
        model.eval()
        total = sum(loss(*batch(row)).item() * len(row[1]) for row in valid)
        return total / sum(len(row[1]) for row in valid)

    initial = validate()
    if not math.isfinite(initial):
        raise FloatingPointError
    print(f"Validación inicial {initial:.5f}", flush=True)
    model.train()
    update = nn.value_and_grad(model, loss)
    rng = random.Random(SEED)
    for step in range(steps):
        index = step % len(train)
        if index == 0:
            rng.shuffle(train)
        value, grads = update(*batch(train[index]))
        optimizer.update(model, grads)
        mx.eval(value, model.trainable_parameters(), optimizer.state)
        if not math.isfinite(value.item()):
            raise FloatingPointError
        print(f"Paso {step + 1}/{steps} · pérdida {value.item():.5f}", flush=True)
        if report:
            report(step + 1)

    final = validate()
    if not math.isfinite(final):
        raise FloatingPointError
    params = dict(tree_flatten(model.trainable_parameters()))
    if not params or any(not k.endswith((".lora_a", ".lora_b")) for k in params):
        raise RuntimeError("Parámetros LoRA inválidos.")
    mx.save_safetensors(str(output / "adapters.safetensors"), params)
    print(f"Validación final {final:.5f} · pico MLX {mx.get_peak_memory() / 1e9:.2f} GB")
    return {"before": initial, "after": final, "peak_bytes": mx.get_peak_memory()}


def run(model_path, data, output, steps):
    data, output = data.resolve(), output.resolve()
    if RUNS.is_symlink() or RUNS not in data.parents or RUNS not in output.parents:
        raise InputError("Los datos y el adaptador deben estar dentro de runs/.")
    if output.exists():
        raise InputError("Elegí una carpeta nueva para guardar el adaptador.")
    if steps < 1:
        raise InputError("La cantidad de pasos debe ser positiva.")
    receipt = None
    if (data / "source.json").exists():
        receipt = json.loads((data / "source.json").read_text())
        if receipt["revision"] != weights.REVISION or any(
                weights.digest(data / (name + ".jsonl")) != receipt[name + "_sha256"]
                for name in ("train", "valid")):
            raise InputError("Los datos cambiaron desde su preparación.")
    train, valid = (_read_split(data / f"{name}.jsonl",
                                expected=receipt[name + "_sha256"] if receipt else None)
                    for name in ("train", "valid"))
    model, tokenizer = _load(model_path)
    train = _encode(tokenizer, train, "train.jsonl")
    valid = _encode(tokenizer, valid, "valid.jsonl")
    return fit(model, train, valid, steps, output, receipt)


def _config(steps):
    return {"model": weights.MODEL, "revision": weights.REVISION,
            "fine_tune_type": "lora", "num_layers": LAYERS, "lora_parameters": LORA,
            "batch_size": 1, "iters": steps, "seed": SEED, "mask_prompt": True}


def fit(model, train, valid, steps, output, receipt, **kwargs):
    print(f"Entrenamiento local · {len(train)} ejemplos · {len(valid)} de validación", flush=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        metrics = _train(model, train, valid, steps, stage, **kwargs)
        config = _config(steps)
        (stage / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        if receipt is not None:
            checksums = {k: weights.digest(stage / k) for k in ("adapter_config.json", "adapters.safetensors")}
            receipt.update(checksums, steps=steps, metrics=metrics, train=len(train), valid=len(valid))
            (stage / "source.json").write_text(json.dumps(receipt, allow_nan=False))
        if output.exists() or output.is_symlink():
            raise InputError("El destino del adaptador ya existe.")
        stage.rename(output)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ajuste LoRA local de Qwen3 para borradores.")
    parser.add_argument("--model", type=Path, required=True, help="Directorio local verificado")
    parser.add_argument("--data", type=Path, required=True, help="Carpeta en runs/ con train.jsonl y valid.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Directorio nuevo en runs/")
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        run(args.model, args.data, args.output, args.steps)
    except InputError as exc:
        parser.error(str(exc))
    except Exception as exc:
        # Third-party errors may contain the input being tokenized.
        print(f"No se pudo completar el ajuste local ({type(exc).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
