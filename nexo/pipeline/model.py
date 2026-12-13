"""Qwen2 stage. The only trainable values are the local LoRA B matrices."""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock
from mlx_lm.tuner.lora import LoRALinear
from safetensors import safe_open

from nexo.weights import WEIGHTS
from .manifest import HEAD_IDS, RANK, RATE, SCALE, SEED, build, verify_config


def _cpu(x):
    if x.dtype == mx.bfloat16:
        x = x.astype(mx.float32)  # NumPy cannot import the BF16 buffer protocol.
    values = np.array(x, dtype=np.float32)
    if not np.isfinite(values).all():
        raise FloatingPointError("Tensor no finito")
    return values


def _embedding(store, only_head=False):
    def read(part):
        name = "model.embed_tokens." + part
        if only_head:
            return mx.array(store.get_slice(name)[HEAD_IDS[0]:HEAD_IDS[-1] + 1])
        return mx.array(store.get_tensor(name))
    return read("weight"), read("scales"), read("biases")


class Stage:
    """Construct assigned blocks only. The final stage needs just four output rows."""

    def __init__(self, cuts: list[int], index: int):
        if type(index) is not int or not 0 <= index < len(cuts) - 1:
            raise ValueError("Índice de etapa inválido")
        if cuts[-1] == 48:
            from .large import build as build_large, reader

            self.manifest = build_large(cuts)
            config = self.manifest["config"]
            source = reader(self.manifest, index)
        else:
            self.manifest = build(cuts)
            config = verify_config()
            source = safe_open(WEIGHTS / "model.safetensors", framework="numpy")
        self.first, self.final = index == 0, index == len(cuts) - 2
        self.layers, self.projections = [], []
        self.quant = self.manifest["quantization"]
        args = ModelArgs.from_dict(config)
        self.width, self.vocab = args.hidden_size, args.vocab_size
        self.dtype = mx.float16 if self.quant else mx.bfloat16
        mx.set_cache_limit(64 * 1024 * 1024)
        with source as store:
            def read(key):
                value = store.get_tensor(key)
                if self.quant:
                    return mx.array(value)
                # The BF16 reader returns MLX arrays. Never copy large tensors
                # through NumPy or upcast the frozen layers.
                if value.dtype != mx.bfloat16:
                    raise ValueError("Se requieren pesos BF16")
                return value

            if self.first:
                if self.quant:
                    self.embedding = _embedding(store)
                else:
                    self.embedding = read("model.embed_tokens.weight")
                    if self.embedding.shape != (self.vocab, self.width):
                        raise ValueError("Tabla de entrada incompatible")
                    mx.eval(self.embedding)
            for i in range(cuts[index], cuts[index + 1]):
                block = TransformerBlock(args)
                if self.quant:
                    nn.quantize(block, **self.quant)
                prefix = f"model.layers.{i}."
                block.load_weights([
                    (k[len(prefix):], read(k))
                    for k, spec in self.manifest["tensors"].items()
                    if spec["stage"] == index and k.startswith(prefix)
                ])
                block.freeze()
                # Per-layer streams make A invariant to the partition. No dropout.
                rng = np.random.default_rng([SEED, i])
                for name in ("q_proj", "v_proj"):
                    base = getattr(block.self_attn, name)
                    proj = LoRALinear.from_base(base, r=RANK, scale=SCALE)
                    proj.lora_a = mx.array(rng.uniform(-1, 1, proj.lora_a.shape)
                                           / args.hidden_size**0.5, dtype=mx.float32)
                    proj.freeze(keys=["lora_a"], recurse=False)
                    setattr(block.self_attn, name, proj)
                    self.projections.append(proj)
                self.layers.append(block)
                mx.eval(block.parameters())
            if self.final:
                if args.tie_word_embeddings:
                    if self.first:
                        tied = [t[mx.array(HEAD_IDS)] for t in self.embedding]
                    else:
                        tied = _embedding(store, only_head=True)
                    head = mx.dequantize(*tied, **self.quant)
                else:
                    head = read("lm_head.weight")
                if head.shape != (len(HEAD_IDS), self.width):
                    raise ValueError("Cabeza de clasificación incompatible")
                self.head = head.astype(mx.float32)
                self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
                self.norm.weight = read("model.norm.weight")
                self.norm.freeze()
                mx.eval(self.head, self.norm.weight)
        self.b = mx.zeros((sum(p.lora_b.size for p in self.projections),))
        self.optim = optim.Adam(learning_rate=RATE, bias_correction=True)
        self.optim.init({"b": self.b})
        self.pending = 0
        self.grad = mx.zeros_like(self.b)

    def _input(self, x):
        if self.first:
            if x.dtype != np.int32 or x.ndim != 2 or x.min() < 0 or x.max() >= self.vocab:
                raise ValueError("Tokens inválidos")
            ids = mx.array(x)
            if not self.quant:
                return self.embedding[ids]
            return mx.dequantize(*(t[ids] for t in self.embedding), **self.quant)
        if x.dtype != np.float32 or x.ndim != 3 or x.shape[2] != self.width or not np.isfinite(x).all():
            raise ValueError("Activaciones inválidas")
        return mx.array(x, dtype=self.dtype)

    def _bind(self, b):
        start = 0
        for p in self.projections:
            end = start + p.lora_b.size
            p.lora_b = b[start:end].reshape(p.lora_b.shape)
            start = end

    def _run(self, b, hidden, last):
        self._bind(b)
        # MLX's short-query Metal kernel lacks the logsumexp needed by
        # attention VJPs. Right padding is invisible through the causal mask.
        width = hidden.shape[1]
        if width < 32:
            hidden = mx.pad(hidden, [(0, 0), (0, 32 - width), (0, 0)])
        for layer in self.layers:
            hidden = layer(hidden, mask="causal")
        if not self.final:
            return hidden[:, :width]
        states = self.norm(hidden[mx.arange(hidden.shape[0]), mx.array(last)])
        return states.astype(mx.float32) @ self.head.T

    def forward(self, x, last, targets):
        return _cpu(self._run(self.b, self._input(x), last))

    def backward(self, x, last, targets, dy):
        """Recompute on the same B. Only the last stage seeds the VJP with dL/dL."""
        hidden = self._input(x)
        if self.final:
            if dy is not None:
                raise ValueError("La última etapa calcula la pérdida")
            cotangent = mx.array(1.0)
        else:
            if dy is None or dy.dtype != np.float32 or dy.shape != hidden.shape or not np.isfinite(dy).all():
                raise ValueError("Gradiente entrante inválido")
            cotangent = mx.array(dy, dtype=self.dtype)

        def objective(b, h):
            y = self._run(b, h, last)
            if self.final:
                return nn.losses.cross_entropy(y, mx.array(targets), reduction="mean")
            return y

        try:
            if self.first and self.final:
                # Independent, end-to-end reverse pass of the monolithic reference.
                out, db = mx.value_and_grad(objective)(self.b, hidden)
                dx = None
            else:
                (out,), (db, dh) = mx.vjp(objective, [self.b, hidden], [cotangent])
                dx = None if self.first else _cpu(dh)
        finally:
            self._bind(self.b)  # never retain tracers on the LoRA modules
        self.grad = self.grad + db
        if not mx.all(mx.isfinite(self.grad)).item():
            raise FloatingPointError("Gradiente de LoRA no finito")
        self.pending += 1
        return dx, float(_cpu(out)) if self.final else None

    def gradients(self):
        if not self.pending:
            raise ValueError("No hay gradientes acumulados")
        return _cpu(self.grad / self.pending)

    def adapters(self):
        return _cpu(self.b)

    def update(self, n_microbatches):
        if self.pending != n_microbatches or not self.pending:
            raise ValueError("Cantidad de microbatches incompatible")
        self.b = self.optim.apply_gradients({"b": self.grad / self.pending}, {"b": self.b})["b"]
        mx.eval(self.b, self.optim.state)
        self.grad = mx.zeros_like(self.b)
        self.pending = 0

    def state(self):
        if self.pending:
            raise ValueError("Quedan gradientes sin aplicar")
        moments = self.optim.state["b"]
        return {"b": self.adapters(), "m": _cpu(moments["m"]), "v": _cpu(moments["v"]),
                "lr": np.array([RATE], np.float32), "step": np.array([self.optim.step.item()], np.int32),
                "seed": np.array([SEED], np.int32)}

    def restore(self, state):
        schema = self.state()
        if set(state) != set(schema) or any(
            v.dtype != schema[k].dtype or v.shape != schema[k].shape or not np.isfinite(v).all()
            for k, v in state.items()
        ) or any(not np.array_equal(state[k], schema[k]) for k in ("lr", "seed")):
            raise ValueError("Estado de etapa incompatible")
        if state["step"][0] < 0 or np.any(state["v"] < 0):
            raise ValueError("Estado de Adam inválido")
        self.b = mx.array(state["b"])
        self.optim.state = {
            "b": {k: mx.array(state[k]) for k in ("m", "v")},
            "step": mx.array(int(state["step"][0]), dtype=mx.uint64),
            "learning_rate": mx.array(RATE),
        }
