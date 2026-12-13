"""Verify likely spans from the public article in one causal forward.

greedy() is model independent. demo() uses the optional 14B engine on C,
its existing authenticated Hub, verified LoRA checkpoint and tokenizer.
Only the fixed synthetic question and public guide are sent to the model.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Completion:
    ids: tuple[int, ...]
    finish_reason: str
    passes: int
    proposed: int
    accepted: int


def _tokens(values, vocab, bound):
    if (not isinstance(values, (tuple, list)) or len(values) > bound
            or any(type(x) is not int or not 0 <= x < vocab for x in values)):
        raise ValueError("Identificadores fuera de rango.")
    return tuple(values)


def _suggest(guide, generated, limit):
    if not limit:
        return ()
    if not generated:
        return guide[:limit]
    # Resume after the longest recent phrase already emitted by the model.
    for size in range(min(12, len(generated), len(guide)), 0, -1):
        suffix = tuple(generated[-size:])
        for end in range(size, len(guide)):
            if guide[end-size:end] == suffix:
                return guide[end:end+limit]
    return ()


async def greedy(predict, prompt, guide, *, eos, vocab=152064, context=384,
                 max_new=48, window=24):
    """predict(input_ids, positions) -> the last positions greedy next-token IDs.

    The first output scores the first proposal from the *previous* position.
    No proposal, even the last one, can be emitted unless the target chose it.
    A window of zero is the ordinary one-pass-per-token reference.
    """
    for n, cap in ((vocab, 152064), (context, 384), (max_new, 384), (window, 32)):
        if type(n) is not int or not 0 <= n <= cap:
            raise ValueError("Límites de generación inválidos.")
    prompt = _tokens(prompt, vocab, context)
    guide = _tokens(guide, vocab, 4096)
    stops = _tokens(eos, vocab, 8)
    if not prompt or not max_new or not stops or set(guide).intersection(stops):
        raise ValueError("Se requieren entrada, guía válida y tokens de fin.")
    output = []
    accepted = proposed = passes = 0
    while len(output) < max_new and len(prompt) + len(output) <= context:
        prefix = prompt + tuple(output)
        room = min(window, context-len(prefix), max_new-len(output)-1)
        draft = _suggest(guide, output, room)
        count = len(draft) + 1
        raw = await predict(prefix + draft, count)
        predicted = _tokens(raw, vocab, count)
        if len(predicted) != count:
            raise ValueError("El modelo no devolvió todas las posiciones solicitadas.")
        passes += 1
        proposed += len(draft)
        for i, token in enumerate(predicted):
            if token in stops:
                return Completion(tuple(output), "stop", passes, proposed, accepted)
            output.append(token)
            if i == len(draft) or draft[i] != token:
                break
            accepted += 1
    return Completion(tuple(output), "length", passes, proposed, accepted)


QUESTION = "¿Cómo solicito la revisión de un video?"
GUIDE = "En Contenido, elegí el video y tocá Solicitar revisión."
CUTS = (0, 27, 31, 48)


async def _prefix(hub, local, revision, suffix, prompt, hint, eos, *, window, max_passes):
    """Use the already authenticated Hub. Keep one identity per stage per attempt."""
    import re
    import uuid
    import numpy as np

    nodes = ("draft14-0", "draft14-1")
    peers = hub.nodes()
    machines = [peers.get(node, {}).get("machine") for node in nodes]
    hosts = [local, *machines]
    if (any(not isinstance(x, str) or not re.fullmatch("[0-9a-f]{32}", x)
            or x == "0" * 32 for x in hosts) or len(set(hosts)) != 3):
        raise ConnectionError("Se necesitan tres equipos identificados.")
    run, attempt = uuid.uuid4().hex, uuid.uuid4().hex
    pids, peaks = {}, [0, 0, 0]
    step = 0
    initial = hub.transfer_bytes

    def check_peers():
        current = hub.nodes()
        if [current.get(n, {}).get("machine") for n in nodes] != machines:
            raise ConnectionError("Cambió una de las etapas del 14B.")

    async def predict(ids, count):
        nonlocal step
        if step >= max_passes:
            raise TimeoutError("Se alcanzó el límite de pasadas del borrador.")
        x = np.asarray([ids], dtype=np.int32)
        for i, node in enumerate(nodes):
            check_peers()
            meta = dict(run=run, attempt=attempt, stage=i, step=step,
                        op="draft_forward", revision=revision)
            info, arrays = await hub.call(node, meta, {"x": x}, timeout=120)
            check_peers()
            x = arrays.get("x")
            pid, peak, budget = (info.get(k) for k in ("pid", "peak_bytes", "budget_bytes"))
            if (info.get("revision") != revision or info.get("cuts") != list(CUTS)
                    or type(info.get("stage")) is not int or info["stage"] != i
                    or type(pid) is not int or pid <= 0 or pids.setdefault(i, pid) != pid
                    or type(peak) is not int or type(budget) is not int or not 0 < peak <= budget
                    or arrays.keys() != {"x"} or not isinstance(x, np.ndarray)
                    or x.shape != (1, len(ids), 5120) or x.dtype != np.float32
                    or not np.isfinite(x).all()):
                raise ValueError("Respuesta incompatible de la etapa remota.")
            peaks[i] = max(peaks[i], peak)
        next_ids, peak = await suffix(x, count)
        check_peers()
        peaks[2] = max(peaks[2], peak)
        step += 1
        return next_ids

    completion = await greedy(predict, prompt, hint, eos=eos, window=window, max_new=24)
    if completion.finish_reason != "stop" or not completion.ids:
        raise ValueError("No se obtuvo un borrador completo.")
    return completion, peaks, hub.transfer_bytes - initial


def _adapter(model, path, train, manifest, mx):
    import hashlib
    import io
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    adapter = path / train.ADAPTER
    if adapter.is_symlink() or not 0 < adapter.stat().st_size <= 16 << 20:
        raise ValueError("Tamaño de LoRA incompatible.")
    raw = adapter.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["adapter_sha256"]:
        raise ValueError("El adaptador cambió después de la verificación.")
    weights = mx.load(io.BytesIO(raw), format="safetensors")
    model.freeze()
    linear_to_lora_layers(model, train.ft.LAYERS, train.ft.LORA)
    params = dict(tree_flatten(model.trainable_parameters()))
    expected = {f"model.layers.{layer}.{key}.lora_{leaf}"
                for layer in range(44, 48) for key in ("self_attn.q_proj", "self_attn.v_proj")
                for leaf in ("a", "b")}
    if (params.keys() != expected or weights.keys() != expected
            or any(t.shape != params[k].shape or t.dtype != params[k].dtype
                   or not mx.all(mx.isfinite(t)).item() for k, t in weights.items())):
        raise ValueError("Los tensores LoRA no coinciden con las cuatro capas esperadas.")
    model.load_weights(list(weights.items()), strict=False)
    model.eval()


def _score(x, count, path, manifest, limits, swaps):
    """Never keep C's LoRA suffix resident while loading the earlier frozen blocks."""
    import gc
    from contextlib import ExitStack
    import mlx.core as mx
    from nexo.drafts import train14 as train, shard14 as shard, stream14

    budget = limits["budget_bytes"]
    stream14.check_memory(limits["resident_bytes"], budget, swaps)
    with ExitStack() as cleanup:
        cleanup.callback(mx.set_memory_limit, mx.set_memory_limit(budget))
        cleanup.callback(mx.set_cache_limit, mx.set_cache_limit(96 << 20))
        cleanup.callback(mx.clear_cache)
        cleanup.callback(gc.collect)
        mx.clear_cache()
        mx.reset_peak_memory()
        hidden, = shard.blocked_forward(shard.WEIGHTS, 2, [x], limits["block_layers"], stop=44)
        stream14.check_memory(limits["resident_bytes"], budget, swaps)
        model = shard.load_stage(shard.WEIGHTS, 2, start=44)
        try:
            _adapter(model, path, train, manifest, mx)
            h = model.model(mx.array(hidden, dtype=mx.bfloat16))
            scores = model.lm_head(h[:, -count:])
            if (scores.shape != (1, count, shard.VOCAB)
                    or not mx.all(mx.isfinite(scores)).item()):
                raise FloatingPointError("Salida inválida del 14B.")
            tokens = mx.argmax(scores, axis=-1)[0].tolist()
            del scores, h
            stream14.check_memory(0, budget, swaps)
            return tokens, int(mx.get_peak_memory())
        finally:
            del model


async def demo(hub, tokenizer, checkpoint, manifest_sha256, *, budget_bytes,
               block_layers=4, window=24, max_passes=6):
    """Called by C under its existing training lock, only after tune() returns.

    Uses the pinned tokenizer of that training run. Never opens a new listener,
    accepts an inbox message, or sends a reply to a creator.
    """
    import asyncio
    import json
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from nexo.drafts import train14 as train, shard14 as shard, stream14
    from nexo.pipeline.transport import machine_id

    if (tuple(shard.CUTS) != CUTS or train.ft.LAYERS != 4 or shard.WIDTH != 5120
            or shard.VOCAB != 152064 or shard.MAX_TOKENS != 384
            or type(block_layers) is not int or not 1 <= block_layers <= 8
            or type(max_passes) is not int or not 1 <= max_passes <= 24):
        raise ValueError("Se necesita el perfil generativo 27/4/17.")
    started = time.monotonic()
    path = Path(checkpoint)
    manifest = train.verify_checkpoint(path, manifest_sha256)
    config = json.loads((path / train.CONFIG).read_bytes())
    if (manifest.get("stage") != 2 or manifest.get("dtype") != "bfloat16"
            or not 1 <= manifest["steps"] <= 64 or manifest["changed_tensors"] < 1
            or config != {**train.ft._config(manifest["steps"]), "model": manifest["model"],
                          "revision": shard.REVISION}):
        raise ValueError("Checkpoint incompatible con la demo.")
    limits = train.limits(budget_bytes, block_layers)
    swaps = stream14.check_memory(limits["resident_bytes"], limits["budget_bytes"])
    messages = [{"role": "system", "content": "Sos soporte de Kora. Respondé la consulta del "
                 "creador con los pasos de la guía, sin agregar saludos ni comentarios.\nGuía: " + GUIDE},
                {"role": "user", "content": QUESTION}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            enable_thinking=False, tokenize=True)
    hint = tokenizer.encode(GUIDE, add_special_tokens=False)
    if not hint or len(prompt) + 24 > 384:
        raise ValueError("El tokenizer no corresponde al caso sintético.")
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as executor:
        async def suffix(x, count):
            return await loop.run_in_executor(executor, _score, x, count, path, manifest, limits, swaps)

        async with asyncio.timeout_at(loop.time() + max(0, 600 - (time.monotonic() - started))):
            result, peaks, traffic = await _prefix(
                hub, machine_id(), shard.REVISION, suffix, prompt, hint, [tokenizer.eos_token_id],
                window=window, max_passes=max_passes)
    train.verify_checkpoint(path, manifest_sha256)
    text = tokenizer.decode(list(result.ids), skip_special_tokens=True).strip()
    if not text:
        raise ValueError("El borrador está vacío.")
    return dict(synthetic=True, delivered=False, model=manifest["model"], revision=shard.REVISION,
                manifest_sha256=manifest_sha256, question=QUESTION, guide=GUIDE, draft=text,
                passes=result.passes, proposed=result.proposed, accepted=result.accepted,
                output_tokens=len(result.ids), cuts=list(CUTS), peak_bytes=peaks,
                transfer_bytes=traffic, elapsed_ms=round((time.monotonic() - started) * 1000))
