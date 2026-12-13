"""One offline, fictional support preview using the same two authenticated workers."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import time
import uuid

import numpy as np
from tokenizers import Tokenizer

from nexo.pipeline.guide_decode import greedy
from . import shard14, train14

QUESTION = "¿Cómo solicito la revisión de un video?"
GUIDE = "En Contenido, elegí el video y tocá Solicitar revisión."
SHORT_QUESTION = "¿Dónde puedo ver lo que cobré?"
SHORT_GUIDE = "Abrí Pagos."
LIMIT = 24
TIMEOUT = 600


def prompt(*, short=False):
    from .cluster14 import TOKENIZER_SHA256, SYSTEM

    path = shard14.WEIGHTS / "tokenizer.json"
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Ruta de tokenizador inválida.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Tokenizador no verificado.")
    t = Tokenizer.from_buffer(raw)
    question, guide = (SHORT_QUESTION, SHORT_GUIDE) if short else (QUESTION, GUIDE)
    instruction = ("Respondé solo con el paso de la guía, en una oración, sin explicaciones."
                   if short else "Respondé con los pasos de la guía, sin saludos ni comentarios.")
    text = (f"<|im_start|>system\n{SYSTEM} {instruction}"
            f"\nGuía: {guide}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    tokens = t.encode(text, add_special_tokens=False).ids
    if t.token_to_id("<|im_end|>") != 151645 or len(tokens) + LIMIT > shard14.MAX_TOKENS:
        raise ValueError("Longitud o marcador de cierre inválidos.")
    return t, tokens


async def generate(hub, machines, status, budget_bytes, *, short=False):
    from .cluster14 import NODES, checked_output, placement

    start = time.monotonic()
    before = hub.transfer_bytes
    key = status.data["metrics"]["manifest_sha256"]
    output = status.output / "adapter"
    seq, peers = [], {}
    passes = 0
    question, guide = (SHORT_QUESTION, SHORT_GUIDE) if short else (QUESTION, GUIDE)
    limit = 12 if short else LIMIT
    receipt = dict(question=question, guide=guide, model=status.data["model"],
                   sample="fictional", adapter_manifest=key, limit=limit,
                   delivered=False, external_model_calls=0, staff_review=True)

    def write(phase, **changes):
        receipt.update(status=phase, elapsed_ms=round(1000 * (time.monotonic() - start)),
                       tokens=len(seq), passes=passes, transfer_bytes=hub.transfer_bytes - before, **changes)
        with tempfile.NamedTemporaryFile("w", dir=status.output, delete_on_close=False) as f:
            json.dump(receipt, f, ensure_ascii=False, allow_nan=False)
            f.close()
            os.replace(f.name, status.output / "preview.json")

    try:
        write("verifying")
        async with asyncio.timeout(TIMEOUT):
            from .decode14 import next_tokens
            t, tokens = await asyncio.to_thread(prompt, short=short)
            manifest = train14.verify_checkpoint(output, key)
            if manifest["adapter_sha256"] != status.data["metrics"]["adapter_sha256"]:
                raise ValueError("El adaptador cambió después del entrenamiento.")
            attempt = uuid.uuid4().hex
            hint = t.encode(guide, add_special_tokens=False).ids

            async def predict(ids, count):
                nonlocal passes
                step = passes
                passes += 1
                if passes > limit:
                    raise TimeoutError
                # The trailing positions are guide proposals, never output.
                seq[:] = ids[len(tokens):len(ids) - count + 1]
                write("generating")
                x = np.asarray([ids], dtype=np.int32)
                for i, name in enumerate(NODES):
                    if not machines or placement(hub) != machines:
                        raise ConnectionError("Se desconectó un nodo.")
                    meta = dict(run=status.data["run"], attempt=attempt, stage=i, step=100 + step,
                                op="draft_forward", revision=shard14.REVISION)
                    info, arrays = await hub.call(name, meta, {"x": x}, timeout=180)
                    x = checked_output(i, x.shape[1], info, arrays)
                    if placement(hub) != machines or peers.setdefault(name, info["pid"]) != info["pid"]:
                        raise ConnectionError("Cambió el nodo durante la generación.")
                # Reading several GB of files can temporarily increase macOS
                # pressure. Retry a bounded local pass without new remote work.
                for retry in range(21):
                    try:
                        return await asyncio.to_thread(next_tokens, x, output, key, budget_bytes, count)
                    except MemoryError:
                        if retry == 20:
                            raise
                        await asyncio.sleep(4)

            result = await greedy(predict, tokens, hint, eos=[151645], vocab=shard14.VOCAB,
                                  context=shard14.MAX_TOKENS, max_new=limit, window=10 if short else 16)
            seq[:] = result.ids
            receipt.update(proposed=result.proposed, accepted=result.accepted)
            if result.finish_reason != "stop":
                write("truncated", finish_reason="length")
                return
            text = t.decode(seq, skip_special_tokens=False).strip()
            if not text or len(text) > 400 or not text.isprintable():
                raise ValueError("El borrador requiere revisión.")
            train14.verify_checkpoint(output, key)
            write("completed", text=text, finish_reason="stop")
    except TimeoutError:
        write("timeout")
    except Exception as error:
        write("failed", error=type(error).__name__)
