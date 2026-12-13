"""The fixed 16/8 cut for Nexo's pinned Qwen2.5. Do not import in the scheduler."""
import json

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock
from mlx_lm.utils import load_tokenizer
from safetensors import safe_open

from .model import LAYERS, Model, read_rows
from .weights import WEIGHTS


class StageNet(nn.Module):
    """Allocate only owned blocks. Keep their global names in adapter exports."""
    def __init__(self, prefix):
        super().__init__()
        mx.set_cache_limit(64 * 1024 * 1024)
        cfg = json.loads((WEIGHTS / "config.json").read_text())
        args = ModelArgs.from_dict(cfg)
        cut = args.num_hidden_layers - LAYERS
        if args.model_type != 'qwen2' or not args.tie_word_embeddings or cut != 16:
            raise ValueError("El corte requiere el Qwen fijado en Nexo.")
        self.start, self.end = (0, cut) if prefix else (cut, args.num_hidden_layers)
        self.model = nn.Module()
        if prefix:
            self.model.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        else:
            self.model.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.model.layers = [TransformerBlock(args) for _ in range(self.start, self.end)]
        nn.quantize(self, **cfg['quantization'])
        owned = []
        with safe_open(str(WEIGHTS / 'model.safetensors'), framework='mlx', backend='pread') as f:
            for key in f.keys():
                if key.startswith('model.layers.'):
                    _, _, layer, suffix = key.split('.', 3)
                    index = int(layer)
                    if self.start <= index < self.end:
                        owned.append((f"model.layers.{index - self.start}.{suffix}", f.get_tensor(key)))
                elif key.startswith('model.embed_tokens.' if prefix else 'model.norm.'):
                    owned.append((key, f.get_tensor(key)))
        self.base_bytes = sum(t.nbytes for _, t in owned)
        self.base_tensors = len(owned)
        self.load_weights(owned, strict=True)
        self.freeze()
        self.eval()
        mx.eval(self.parameters())

    @property
    def layers(self):
        return self.model.layers


class Prefix(Model):
    def __init__(self):
        self.net = StageNet(True)
        self._prefix_end = self.net.end
        self.tokenizer = load_tokenizer(WEIGHTS)
        self.cached = None

    def export(self, path):
        # The class head needs only four rows of the full tied embedding.
        ids = [self.tokenizer.encode(c, add_special_tokens=False) for c in 'ABCD']
        if any(len(row) != 1 for row in ids):
            raise ValueError("Cada clase debe ocupar un token.")
        head = self.net.model.embed_tokens(mx.array(ids).flatten()).astype(mx.float32)
        features = {"head": head}
        for split, batches in zip(('train', 'eval'), prepare(self)):
            for i, batch in enumerate(batches):
                for key, value in zip(('hidden', 'last', 'labels'), batch):
                    features[f'{split}.{i}.{key}'] = value
        mx.save_safetensors(str(path), features)


def prepare(model):
    train = model.training_order(read_rows("train"))
    return model.batches(train), model.batches(read_rows("eval"))


class Tail(Model):
    def __init__(self, path):
        self.net = StageNet(False)
        features = mx.load(str(path))
        self.head = features.pop("head")
        self._init_adapters(self.net.start)

        def unpack(split):
            count = sum(k.startswith(split + '.') and k.endswith('.hidden') for k in features)
            if not count:
                raise ValueError("Faltan activaciones de " + split)
            return [tuple(features[f'{split}.{i}.{key}'] for key in ('hidden', 'last', 'labels'))
                    for i in range(count)]

        self.train_data, self.eval_data = unpack('train'), unpack('eval')
        mx.eval(self.train_data, self.eval_data)
