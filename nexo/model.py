"""Real, constrained next-token fine-tuning on Apple Silicon.

Every participant uses identical frozen LoRA A matrices. Consequently averaging
B matrices is exactly averaging the applied weight updates, even after multiple
local optimizer steps. No optimizer state is exchanged.
"""
import asyncio
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .weights import MODEL, REVISION, ROOT, WEIGHTS

LABELS = ("envios", "pagos", "devoluciones", "cuenta")
RANK, LAYERS, SCALE, BATCH = 8, 8, 12.0, 8
LORA_SEED = 2026
PROJECTIONS = ("q_proj", "v_proj")
LEARNING_RATE, DECAY = 0.00045, 0.4
INSTRUCTION = ("Clasifica el mensaje. A: envío o entrega. B: pago o factura. "
               "C: devolución o cambio. D: acceso o cuenta. Responde solo A, B, C o D.")
SCHEMA = f"qwen-nexo-v1-{REVISION}-{RANK}-{LAYERS}-{SCALE}"


def read_rows(split):
    with (ROOT / "data" / f"{split}.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def loss_fn(net, hidden, last, targets, head):
    import mlx.nn as nn

    logits = finish(net, hidden, last, head)
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def finish(net, hidden, last, head):
    import mlx.core as mx

    for layer in net.layers[-LAYERS:]:
        hidden = layer(hidden, mask="causal")
    # Causal attention makes right padding invisible at each final real token.
    states = net.model.norm(hidden[mx.arange(hidden.shape[0]), last])
    return states.astype(mx.float32) @ head.T


class Model:
    def __init__(self):
        # The coordinator can validate a task and its recipe without loading MLX.
        import mlx.core as mx
        from mlx_lm import load

        if not (WEIGHTS / "model.safetensors").is_file():
            raise FileNotFoundError("Faltan los pesos. Ejecutá python -m nexo.weights.")
        mx.set_cache_limit(64 * 1024 * 1024)
        self.net, self.tokenizer = load(str(WEIGHTS))
        self.net.freeze()
        self._prefix_end = len(self.net.layers) - LAYERS
        ids = [self.tokenizer.encode(l, add_special_tokens=False) for l in "ABCD"]
        assert all(len(x) == 1 for x in ids) and self.net.args.tie_word_embeddings
        self.head = self.net.model.embed_tokens(mx.array(ids).flatten()).astype(mx.float32)
        self._init_adapters(self._prefix_end)

    def _init_adapters(self, start):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.tuner.lora import LoRALinear

        rng = np.random.default_rng(LORA_SEED)
        self.layers = {}
        for i, block in enumerate(self.net.layers[-LAYERS:], start=start):
            attention = block.self_attn
            for name in PROJECTIONS:
                layer = LoRALinear.from_base(getattr(attention, name), r=RANK, scale=SCALE)
                width = layer.lora_a.shape[0]
                layer.lora_a = mx.array(rng.uniform(-1, 1, (width, RANK)) / width**0.5,
                                        dtype=mx.float32)
                layer.freeze(keys=["lora_a"], recurse=False)
                setattr(attention, name, layer)
                self.layers[f"model.layers.{i}.self_attn.{name}"] = layer

        self.initial = np.zeros(sum(m.lora_b.size for m in self.layers.values()), np.float32)
        assert all(k.endswith(".lora_b") for k, _ in tree_flatten(self.net.trainable_parameters()))
        self.fixed = {f"{k}.lora_a": np.array(m.lora_a) for k, m in self.layers.items()}
        self.cached = None
        mx.eval(self.net.parameters(), self.head)

    def _arrays(self, flat):
        if flat.shape != self.initial.shape or not np.isfinite(flat).all():
            raise ValueError("El adaptador no es válido")
        offset = 0
        for name, layer in self.layers.items():
            end = offset + layer.lora_b.size
            yield name, flat[offset:end].reshape(layer.lora_b.shape)
            offset = end

    def save(self, flat, path: Path):
        params = {f"{k}.lora_b": v for k, v in self._arrays(flat)}
        save_file({**self.fixed, **params}, str(path), metadata={
            "base_model": MODEL, "schema": SCHEMA, "labels": json.dumps(LABELS),
            "instruction": INSTRUCTION, "scale": str(SCALE),
        })

    def load(self, path: Path):
        with safe_open(str(path), framework="numpy") as store:
            if store.metadata().get("schema") != SCHEMA or any(
                not np.array_equal(store.get_tensor(k), v) for k, v in self.fixed.items()
            ):
                raise ValueError("El adaptador corresponde a otra configuración")
            flat = np.concatenate([store.get_tensor(f"{k}.lora_b").ravel() for k in self.layers])
            if flat.shape != self.initial.shape or not np.isfinite(flat).all():
                raise ValueError("El adaptador no es válido")
            return flat.astype(np.float32)

    def set_weights(self, flat):
        import mlx.core as mx

        for name, array in self._arrays(flat):
            self.layers[name].lora_b = mx.array(array)

    def encode(self, text):
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def _prefix(self, seqs):
        import mlx.core as mx

        width = max(map(len, seqs))
        inputs = mx.array([s + [0] * (width - len(s)) for s in seqs])
        hidden = self.net.model.embed_tokens(inputs)
        for layer in self.net.layers[:self._prefix_end]:
            hidden = layer(hidden, mask="causal")
        mx.eval(hidden)
        return hidden, mx.array([len(s) - 1 for s in seqs])

    def batches(self, rows):
        import mlx.core as mx

        # The prefix is independent of the trainable parameters. Keep just one
        # shard in RAM. The coordinator has a separate cache for validation.
        key = tuple((r["text"], r["label"]) for r in rows)
        if self.cached is None or self.cached[0] != key:
            batches = []
            for start in range(0, len(key), BATCH):
                chunk = key[start:start + BATCH]
                tokens = [self.encode(text) for text, _ in chunk]
                targets = mx.array([LABELS.index(label) for _, label in chunk])
                batches.append((*self._prefix(tokens), targets))
            self.cached = (key, batches)
        return self.cached[1]

    @staticmethod
    def training_order(rows):
        # Interleave categories so the first local steps cannot be dominated
        # by a single intent. Keep this order stable to reuse the frozen prefix.
        groups = [[row for row in rows if row["label"] == label] for label in LABELS]
        balanced = [group[i] for i in range(max(map(len, groups)))
                    for group in groups if i < len(group)]
        return balanced

    def train(self, flat, rows, round_no):
        return self.train_batches(flat, self.batches(self.training_order(rows)), round_no)

    def train_batches(self, flat, batches, round_no):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        self.set_weights(flat)
        self.net.train()
        optimizer = optim.Adam(learning_rate=LEARNING_RATE / round_no**DECAY)
        step = nn.value_and_grad(self.net, loss_fn)
        total_loss = 0
        for i in np.random.default_rng(round_no).permutation(len(batches)):
            hidden, last, targets = batches[i]
            loss, gradients = step(self.net, hidden, last, targets, self.head)
            optimizer.update(self.net, gradients)
            mx.eval(self.net.trainable_parameters(), optimizer.state, loss)
            total_loss += loss.item() * len(targets)
        result = mx.concatenate([m.lora_b.flatten() for m in self.layers.values()])
        return np.array(result, dtype=np.float32), total_loss / sum(len(targets) for _, _, targets in batches)

    def evaluate(self, flat, rows):
        return self.evaluate_batches(flat, self.batches(rows))

    def evaluate_batches(self, flat, batches):
        import mlx.core as mx
        import mlx.nn as nn

        self.set_weights(flat)
        self.net.eval()
        total_loss, scores = 0, []
        for hidden, last, targets in batches:
            logits = finish(self.net, hidden, last, self.head)
            loss = nn.losses.cross_entropy(logits, targets, reduction="sum")
            probs = mx.softmax(logits, axis=-1)
            correct = mx.argmax(probs, axis=-1) == targets
            total_loss += loss.item()
            for score, ok, end in zip(mx.max(probs, axis=-1).tolist(), correct.tolist(), last.tolist()):
                scores.append({"confidence": score, "correct": ok, "tokens": end + 1})
        count = sum(s["correct"] for s in scores)
        return {"loss": total_loss / len(scores), "accuracy": count / len(scores),
                "total": len(scores), "correct": count, "scores": scores}

    def predict(self, flat, text):
        import mlx.core as mx

        self.set_weights(flat)
        self.net.eval()
        tokens = self.encode(text)
        logits = finish(self.net, *self._prefix([tokens]), self.head)
        probs = mx.softmax(logits, axis=-1)[0].tolist()
        return {"label": LABELS[np.argmax(probs)], "confidence": max(probs),
                "probabilities": dict(zip(LABELS, probs)), "tokens": len(tokens)}


class Engine:
    """Serialize MLX work on a dedicated thread so worker polling stays responsive."""
    def __init__(self, rows):
        self.rows = rows
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.model = self.pool.submit(Model).result()
        self.initial = self.model.initial
        self.load = self.model.load
        self.save = self.model.save

    async def evaluate(self, flat):
        return await self.evaluate_rows(flat, self.rows)

    async def evaluate_rows(self, flat, rows):
        """Use only this task's holdout. Bound the cached prefix on large sets."""
        if not rows:
            raise ValueError("La evaluación necesita al menos un ejemplo.")
        loop = asyncio.get_running_loop()
        window = 8 * BATCH
        scores = []
        loss, correct = 0.0, 0
        for start in range(0, len(rows), window):
            part = await loop.run_in_executor(
                self.pool, self.model.evaluate, flat, rows[start:start + window])
            if len(rows) <= window:
                return part
            loss += part["loss"] * part["total"]
            correct += part["correct"]
            scores.extend(part["scores"])
        return {"loss": loss / len(rows), "accuracy": correct / len(rows),
                "total": len(rows), "correct": correct, "scores": scores}

    async def predict(self, flat, text):
        return await asyncio.get_running_loop().run_in_executor(
            self.pool, self.model.predict, flat, text)


class LocalModel:
    """One shard per local worker, with a single GPU queue on this laptop.

    A shallow copy gives each worker its own prefix cache. train(), predict()
    and evaluate() always set the full adapter before touching the shared net.
    Only one can execute on the pool at a time.
    """
    def __init__(self, engine):
        self.initial = engine.initial
        self.model = copy.copy(engine.model)
        self.model.cached = None
        self.pool = engine.pool

    def train(self, flat, rows, round_no):
        return self.pool.submit(self.model.train, flat, rows, round_no).result()
