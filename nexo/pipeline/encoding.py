"""The fixed Qwen classification prompt. No MLX runtime on the coordinator."""
from functools import cache

from tokenizers import Tokenizer

from nexo.weights import WEIGHTS
from .manifest import HEAD_IDS, verify_config

INSTRUCTION = ("Clasifica el mensaje. A: envío o entrega. B: pago o factura. "
               "C: devolución o cambio. D: acceso o cuenta. Responde solo A, B, C o D.")


@cache
def _tokenizer():
    verify_config()
    tok = Tokenizer.from_file(str(WEIGHTS / "tokenizer.json"))
    if [tok.encode(c, add_special_tokens=False).ids for c in "ABCD"] != [[i] for i in HEAD_IDS]:
        raise ValueError("Las etiquetas no coinciden con la cabeza compartida")
    return tok


def encode(texts: list[str]) -> list[list[int]]:
    """Exact system/user template of the pinned tokenizer, without loading a model."""
    tok = _tokenizer()
    prompts = [f"<|im_start|>system\n{INSTRUCTION}<|im_end|>\n"
               f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n" for text in texts]
    return [tok.encode(p, add_special_tokens=False).ids for p in prompts]
