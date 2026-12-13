"""Held-out, paired continuation scoring for Nube, no free-form generation.

Each prompt is used once, without a guide or visible candidate responses. Within
each pair both answers share all tokens up to one terminal word. The decoder's
causal mask ensures that scores for that word do not see it. Reverse the labels
on the paired prompt to control for word frequency. Full reference NLL includes
punctuation and EOS. Contrasts stop *before* punctuation and EOS.
"""
from __future__ import annotations

import asyncio
import gc
import hashlib
import io
import json
import math
import time
import uuid
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
from tokenizers import Tokenizer

from . import cluster14, decode14, lowmem14, shard14


PAIRS = (
    ("Abrí la etiqueta y cambiá el", "color", "nombre",
     "La etiqueta está roja y la quiero verde. ¿Qué cambio?",
     "Quiero renombrar una etiqueta. ¿Qué cambio?"),
    ("Abrí el recordatorio y ajustá la", "fecha", "hora",
     "¿Cómo paso el aviso del lunes al martes?",
     "¿Cómo muevo el aviso de 5 a 6 pm?"),
    ("Entrá en tu perfil y actualizá el", "correo", "teléfono",
     "Cambié de email. ¿Qué actualizo?",
     "Cambié de número para los SMS. ¿Qué actualizo?"),
    ("Tocá Crear y elegí una", "nota", "lista",
     "¿Cómo guardo un párrafo de ideas?",
     "¿Qué creo para ir tachando las compras una por una?"),
    ("Abrí el título y modificá el", "texto", "tamaño",
     "El título tiene una palabra mal escrita. ¿Qué modifico?",
     "La letra del título se ve diminuta. ¿Qué modifico?"),
    ("Tocá Grabar y elegí", "audio", "video",
     "Quiero grabar solo mi voz, sin cámara. ¿Qué elijo?",
     "Quiero grabar cara y voz. ¿Qué elijo?"),
    ("Abrí el documento y elegí la opción de", "editar", "compartir",
     "¿Cómo corrijo un párrafo?",
     "¿Cómo dejo que otra persona lo lea?"),
    ("Abrí la tarea y elegí prioridad", "alta", "baja",
     "Es lo más urgente. ¿Qué prioridad uso?",
     "Puede quedar para el final. ¿Qué prioridad uso?"),
)


@dataclass(frozen=True)
class Case:
    question: str
    reference: str
    foil: str
    inputs: tuple[int, ...]
    labels: tuple[int, ...]
    at: int
    alternative: int


def cases(n=16):
    if type(n) is not int or n < 2 or n > len(PAIRS) * 2 or n % 2:
        raise ValueError("Se requieren pares completos de consultas.")
    path = shard14.WEIGHTS / "tokenizer.json"
    if not path.is_file() or path.is_symlink() or path.parent.is_symlink() or path.stat().st_size > 16 << 20:
        raise ValueError("Tokenizador inválido.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != cluster14.TOKENIZER_SHA256:
        raise ValueError("Tokenizador sin verificar.")
    tokenizer = Tokenizer.from_buffer(raw)
    eos = tokenizer.token_to_id("<|im_end|>")
    if eos != 151645:
        raise ValueError("Falta EOS.")

    def encode(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False).ids)

    existing = {q for q, _ in cluster14.EXAMPLES}
    previous_answers = {a for _, a in cluster14.EXAMPLES}
    rows = []
    for stem, left, right, q1, q2 in PAIRS[:n // 2]:
        prefix = encode(stem)
        for question, word, other in ((q1, left, right), (q2, right, left)):
            if question in existing:
                raise ValueError("Consulta repetida.")
            existing.add(question)
            prompt = (f"<|im_start|>system\n{cluster14.SYSTEM}<|im_end|>\n"
                      f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
            ref = f"{stem} {word}."
            foil = f"{stem} {other}."
            label = encode(ref) + (eos,)
            alt = encode(foil) + (eos,)
            idx = len(prefix)
            if (ref in previous_answers or len(label) != len(alt) or len(label) != idx + 3
                    or label[:idx] != prefix or alt[:idx] != prefix
                    or label[idx] == alt[idx] or label[idx + 1:] != alt[idx + 1:]
                    or label[idx + 1:] != encode(".") + (eos,)
                    or encode(" " + word) != (label[idx],)
                    or encode(" " + other) != (alt[idx],)):
                raise ValueError("El contraste debe cambiar exactamente una palabra de un token.")
            inputs = encode(prompt) + label[:-1]
            if len(inputs) > min(56, shard14.MAX_TOKENS):
                raise ValueError("Ejemplo demasiado largo.")
            rows.append(Case(question, ref, foil, inputs, label, idx, alt[idx]))
    return rows


def _measure(case, logits):
    """One row per causal target including punctuation and end of turn."""
    if logits.shape != (len(case.labels), shard14.VOCAB) or not np.isfinite(logits).all():
        raise ValueError("Proyección incorrecta.")
    rows = np.arange(len(case.labels))
    values = logits[rows, case.labels].astype(np.float64)
    peak = np.max(logits, axis=1)
    logz = peak + np.log(np.exp(logits - peak[:, None]).sum(axis=1, dtype=np.float64))
    losses = logz - values
    margin = float(values[case.at] - logits[case.at, case.alternative])
    # At the branching token the context is identical. The conditional
    # likelihood ratio of the two continuations up to this word is exact.
    return dict(nll=float(losses.mean()), word_nll=float(losses[case.at]),
                alternative_nll=float(losses[case.at] + margin),
                margin=margin, top1_tokens=int(np.sum(np.argmax(logits, axis=1) == case.labels)))


def _project(case, hidden, entry, budget, compact):
    """Stream the BF16 language head once for both models. Accumulate in FP32."""
    import mlx.core as mx

    positions = hidden.astype(mx.float32)
    shape = (shard14.VOCAB, shard14.WIDTH)
    width = min(512, decode14.PROJECTION_ROWS) if compact else decode14.PROJECTION_ROWS
    logits = np.empty((2 * len(case.labels), shape[0]), np.float32)
    for lo in range(0, shape[0], width):
        count = min(width, shape[0] - lo)
        tile = lowmem14._read(entry, shape, lo, count).astype(mx.float32)
        logits[:, lo:lo + count] = np.asarray(positions @ tile.T)
        del tile
        decode14._check_peak(budget)
    return [_measure(case, z) for z in np.split(logits, 2)]


def _score(case, x, raw, requested, compact=False):
    """Replay layers 31..43 once. Evaluate layers 44..47 twice on the same input."""
    import mlx.core as mx

    trainable = lowmem14._keys(lowmem14.START, lowmem14.STOP)
    with decode14._LOCK, ExitStack() as stack:
        budget = decode14._budget(requested)
        stack.callback(mx.set_memory_limit, mx.set_memory_limit(budget))
        stack.callback(mx.set_cache_limit, mx.set_cache_limit(0 if compact else 16 << 20))
        stack.callback(mx.clear_cache)
        stack.callback(gc.collect)
        mx.clear_cache()
        mx.reset_peak_memory()
        params = mx.load(io.BytesIO(raw), format="safetensors")
        if params.keys() != trainable or any(
                v.dtype != mx.float32 or not bool(mx.all(mx.isfinite(v)).item())
                for v in params.values()):
            raise ValueError("Adaptador no válido.")
        length = len(case.inputs)
        if x.dtype != np.float32 or x.shape != (1, length, shard14.WIDTH) or not np.isfinite(x).all():
            raise ValueError("Etapa B inválida.")
        # One block at a time. Keep the same reserve as decode14.
        features, = shard14.blocked_forward(shard14.WEIGHTS, 2, [x], 1, stop=lowmem14.START)
        decode14._check_peak(budget)
        if features.shape != x.shape or not np.isfinite(features).all():
            raise ValueError("Activaciones compartidas inválidas.")
        base = tuned = mx.array(features, dtype=mx.bfloat16)
        del features
        with shard14._reader(shard14.WEIGHTS, 2) as (config, entries):
            for lo in range(lowmem14.START, lowmem14.STOP):
                group = lowmem14._load_group(config, entries, lo, lo + 1, params)
                group.eval()
                tuned = lowmem14._forward(group, tuned, length)
                mx.eval(tuned)
                # Disable both residuals exactly, with no second disk read.
                # Checkpoint tensors are independent of the ephemeral group.
                group.layers[0].self_attn.q_proj.scale = 0.0
                group.layers[0].self_attn.v_proj.scale = 0.0
                base = lowmem14._forward(group, base, length)
                mx.eval(base)
                del group
                lowmem14._release(budget)
            count = len(case.labels)
            positions = mx.concatenate([h[0, -count:] for h in (base, tuned)], axis=0)
            base_score, tuned_score = _project(case, positions, entries["lm_head.weight"], budget, compact)
            decode14._check_peak(budget)
        return dict(base=base_score, tuned=tuned_score, peak_bytes=int(mx.get_peak_memory()))


def _summary(rows, name):
    tokens = sum(r["tokens"] for r in rows)
    scores = [r[name] for r in rows]
    count = len(rows)
    margins = [s["margin"] for s in scores]
    return dict(
        tokens=tokens,
        nll=sum(r[name]["nll"] * r["tokens"] for r in rows) / tokens if tokens else None,
        word_nll=sum(s["word_nll"] for s in scores) / count if count else None,
        alternative_nll=sum(s["alternative_nll"] for s in scores) / count if count else None,
        correct=sum(m > 0 for m in margins),
        ties=sum(m == 0 for m in margins),
        pairs_correct=sum(a > 0 and b > 0 for a, b in zip(margins[::2], margins[1::2])),
        top1_tokens=sum(s["top1_tokens"] for s in scores),
    )


def _describe(index, case):
    return dict(id=index + 1, question=case.question, reference=case.reference, foil=case.foil,
                tokens=len(case.labels), input_tokens=len(case.inputs))


def _previous(resume, metadata, corpus):
    if resume is None:
        return []
    if any(resume.get(k) != v for k, v in metadata.items()):
        raise ValueError("El recibo parcial no corresponde a esta evaluación.")
    for key in ("elapsed_ms", "transfer_bytes", "done", "reconnections"):
        if type(resume.get(key)) is not int or resume[key] < 0:
            raise ValueError("Contador de evaluación inválido.")
    peak = resume.get("remote_peak_bytes")
    if not isinstance(peak, list) or len(peak) != 2 or any(type(v) is not int or v < 0 for v in peak):
        raise ValueError("Memoria de etapas inválida.")
    rows = deepcopy(resume.get("rows"))
    if not isinstance(rows, list) or len(rows) != resume["done"] or len(rows) > len(corpus):
        raise ValueError("Cantidad parcial inválida.")
    for i, row in enumerate(rows):
        expected = _describe(i, corpus[i])
        if (not isinstance(row, dict) or row.keys() != expected.keys() | {"base", "tuned", "peak_bytes"}
                or any(row.get(k) != v for k, v in expected.items())
                or type(row["peak_bytes"]) is not int or row["peak_bytes"] < 0):
            raise ValueError("Cambió la fila guardada.")
        for key in ("base", "tuned"):
            score = row[key]
            if (not isinstance(score, dict)
                    or score.keys() != {"nll", "word_nll", "alternative_nll", "margin", "top1_tokens"}
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in score.values())
                    or min(score["nll"], score["word_nll"], score["alternative_nll"]) < -1e-6
                    or type(score["top1_tokens"]) is not int
                    or not 0 <= score["top1_tokens"] <= row["tokens"]
                    or not math.isclose(score["word_nll"] + score["margin"],
                                        score["alternative_nll"], abs_tol=1e-6)):
                raise ValueError("Puntuación previa inválida.")
    for key in ("base", "tuned"):
        if resume.get(key) != _summary(rows, key):
            raise ValueError("Resumen parcial inconsistente.")
    return rows


async def _attempt(hub, machines, status, budget_bytes, n, report, resume):
    """Report each partial result before advancing. No disk writes or training.

    Pass the previous callback's dict as resume to skip already-scored rows.
    A failed attempt reports partial results and reraises the underlying error.
    """
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError("Presupuesto no válido.")
    data = status.data
    if (data["status"] != "completed" or data["mode"] != "physical_macs"
            or data["model"] != cluster14.QWEN14["model"] or data["step"] != data["steps"]
            or data["revision"] != shard14.REVISION or data["cuts"] != list(shard14.CUTS)
            or data["tokenizer_sha256"] != cluster14.TOKENIZER_SHA256):
        raise ValueError("Se requiere el ajuste distribuido verificado.")
    corpus = await asyncio.to_thread(cases, n)
    key = data["metrics"]["manifest_sha256"]
    raw = await asyncio.to_thread(decode14._checkpoint, status.output / "adapter", key)
    if hashlib.sha256(raw).hexdigest() != data["metrics"]["adapter_sha256"]:
        raise ValueError("El adaptador cambió.")
    fingerprint = json.dumps([asdict(c) for c in corpus], sort_keys=True, separators=(",", ":"))
    metadata = dict(schema="nube-contrast-v1", mode="physical_macs", sample="fictional",
                    model=data["model"], revision=shard14.REVISION, total=n, cuts=list(shard14.CUTS),
                    adapter_manifest=key, adapter_sha256=data["metrics"]["adapter_sha256"],
                    corpus_sha256=hashlib.sha256(fingerprint.encode()).hexdigest(),
                    guide=False, teacher_forcing=True, generated=False,
                    external_model_calls=0, delivered=False)
    results = _previous(resume, metadata, corpus)
    start = len(results)
    run, attempt = uuid.uuid4().hex, uuid.uuid4().hex
    started = time.monotonic()
    previous_ms = (resume or {}).get("elapsed_ms", 0)
    initial_bytes = hub.transfer_bytes - (resume or {}).get("transfer_bytes", 0)
    seen = [start, start]
    workers = {}
    peak = list((resume or {}).get("remote_peak_bytes", [0, 0]))

    def emit(phase, **changes):
        receipt = dict(**metadata, status=phase, done=len(results), a=seen[0], b=seen[1],
                       base=_summary(results, "base"), tuned=_summary(results, "tuned"),
                       pairs=len(results) // 2, resumed=start, rows=deepcopy(results),
                       remote_peak_bytes=peak.copy(), transfer_bytes=hub.transfer_bytes - initial_bytes,
                       elapsed_ms=previous_ms + round(1000 * (time.monotonic() - started)), **changes)
        report(receipt)

    async def forward(stage, i, x):
        if not machines or cluster14.placement(hub) != machines:
            raise ConnectionError("Cambió la ubicación de las etapas.")
        name = cluster14.NODES[stage]
        meta = dict(op="draft_forward", revision=shard14.REVISION, stage=stage,
                    run=run, attempt=attempt, step=i - start)
        rpc = asyncio.create_task(hub.call(name, meta, {"x": x}, timeout=240))
        try:
            info, tensors = await asyncio.shield(rpc)
        except asyncio.CancelledError:
            # Avoid orphaning the other worker with a stale result when a
            # downstream call fails. A second cancellation can still abort.
            await asyncio.gather(rpc, return_exceptions=True)
            raise
        y = cluster14.checked_output(stage, len(corpus[i].inputs), info, tensors)
        signature = tuple(info[k] for k in ("pid", "budget_bytes", "physical_bytes", "recommended_bytes"))
        if cluster14.placement(hub) != machines or workers.setdefault(name, signature) != signature:
            raise ConnectionError("Cambió la etapa remota.")
        peak[stage] = max(peak[stage], info["peak_bytes"])
        seen[stage] = i + 1
        emit("running")
        return y

    queue_a = asyncio.Queue(maxsize=1)
    queue_b = asyncio.Queue(maxsize=1)

    async def first():
        for i in range(start, n):
            x = np.asarray([corpus[i].inputs], dtype=np.int32)
            await queue_a.put(await forward(0, i, x))

    async def second():
        for i in range(start, n):
            await queue_b.put(await forward(1, i, await queue_a.get()))

    async def third():
        for i in range(start, n):
            case, hidden = corpus[i], await queue_b.get()
            for retry in range(16):
                # Keep the exact same verified inputs. Even compact retries use
                # one whole layer at a time and the unchanged 1 GiB reserve.
                compact = retry >= 6
                task = asyncio.create_task(asyncio.to_thread(_score, case, hidden, raw, budget_bytes, compact))
                try:
                    scores = await asyncio.shield(task)
                    break
                except asyncio.CancelledError:
                    # Let an already verified prefix finish and preserve the row
                    # if a later remote example fails during this local pass.
                    scores = await task
                    results.append(dict(**_describe(i, case), **scores))
                    raise
                except MemoryError:
                    if retry == 15:
                        raise
                    emit("running", memory_pause=retry + 1, compact_next=retry >= 5)
                    await asyncio.sleep(8 if compact else 4)
            results.append(dict(**_describe(i, case), **scores))
            emit("running")

    emit("running")
    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(first())
            tasks.create_task(second())
            tasks.create_task(third())
        if len(results) != n:
            raise RuntimeError("Faltan resultados de la última etapa.")
        if await asyncio.to_thread(decode14._checkpoint, status.output / "adapter", key) != raw:
            raise ValueError("El adaptador cambió durante la prueba.")
    except BaseException as error:
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        emit("failed", error=type(error).__name__)
        raise error
    emit("completed")


async def evaluate(hub, machines, status, budget_bytes, n=16, report=None,
                   resume=None, *, retries=2):
    """Evaluate a completed cluster14 run with its two workers still connected.

    Call ``await evaluate(hub, machines, status, budget_bytes)`` after
    ``machines = await cluster14.run(...)``. The synchronous ``report``
    callback receives independent JSON-ready snapshots. To resume a partial
    run, pass the last trusted local snapshot via ``resume``. Checkpoint and
    corpus hashes are checked on every attempt. No training file is modified.

    "correct" counts preferences at the contrast word. "pairs_correct" requires
    both preferences in a pair. "nll" is the token-weighted loss of complete
    reference answers under teacher forcing. None measures free-form quality.
    """
    if type(retries) is not int or not 0 <= retries <= 2:
        raise ValueError("Se admiten hasta dos reconexiones.")
    if resume is not None and not isinstance(resume, dict):
        raise ValueError("Se requiere un recibo de evaluación.")
    if not machines or cluster14.placement(hub) != machines:
        raise ConnectionError("Se requieren tres equipos distintos para evaluar.")
    previous = resume
    attempt_index = (resume or {}).get("reconnections", 0)

    def record(d):
        nonlocal previous
        previous = dict(d, reconnections=attempt_index)
        if report is not None:
            report(deepcopy(previous))

    for attempt in range(retries + 1):
        try:
            await _attempt(hub, machines, status, budget_bytes, n, record, previous)
            return previous
        except (TimeoutError, ConnectionError):
            if attempt == retries or not machines or not previous or previous["status"] != "failed":
                raise
            attempt_index += 1
            wait = time.monotonic()
            record(dict(previous, status="reconnecting"))
            # A worker can repoll or restart. An unexpected machine is never
            # allowed to take over this attempt. Bound idle time to one minute.
            for _ in range(15):
                await asyncio.sleep(4)
                actual = cluster14.placement(hub)
                if actual and actual != machines:
                    record(dict(previous, status="failed", error="MachineChanged"))
                    raise
                if actual == machines:
                    break
            else:
                record(dict(previous, status="failed", error="ReconnectTimeout"))
                raise
            previous["elapsed_ms"] += round(1000 * (time.monotonic() - wait))
