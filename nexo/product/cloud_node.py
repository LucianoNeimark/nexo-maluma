"""One invited Mac for a Nexo run. Only synthetic examples from this checkout."""
import argparse
import base64
from contextlib import contextmanager, suppress
import getpass
import hashlib
import json
import math
import os
import re
import secrets
import sys
from threading import Event, Thread
import time
import warnings

import httpx
import numpy as np

from nexo import weights
from nexo.model import Model, read_rows
from nexo.pipeline.manifest import verify_config

ENDPOINT = "https://nexo-rondas.vercel.app/api/nexo"
_SIZE = 65536
_LEASE_SECONDS = 120
_CORPUS = {
    "train": (160, "511f62fbb9a815375f89adba660a893f09cbc7d18ef4cac5db3a3f858acd87d5"),
    "eval": (40, "bec95ae2820dc64b6a3d0e699333f5c906b4f60b473a52743d8f9f09af5631a6"),
}
_DIGESTS = {split: digest for split, (_, digest) in _CORPUS.items()}


class NodeError(Exception):
    """Only static messages may reach the terminal."""


class _AtCapacity(Exception):
    """A poll temporarily has no registration slot."""


def _say(message):
    print(message, flush=True)


def _invitation():
    code = os.environ.pop("NEXO_JOIN_CODE", None)
    if code is None:
        # Never let getpass fall back to echoed input.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                code = getpass.getpass("Pegá el código de invitación (se oculta al escribir) > ")
            except getpass.GetPassWarning:
                raise NodeError("Abrí el lanzador en una terminal que permita ocultar el código.") from None
    return validate_invitation(code)


def validate_invitation(code):
    code = code.strip()
    if not re.fullmatch(r"nxw_[a-zA-Z0-9_-]{43}", code):
        raise NodeError("Revisá la invitación. El código para aportar empieza con nxw_.")
    return code


def _rows(split):
    try:
        rows = read_rows(split)
    except (OSError, ValueError):
        raise NodeError("No se pudieron leer los ejemplos. Restaurá los datos originales de Nexo.") from None
    count, digest = _CORPUS[split]
    # Hash the exact examples held in memory, including their order (indices
    # are the only reference to the dataset in a job).
    raw = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if len(rows) != count or hashlib.sha256(raw).hexdigest() != digest:
        raise NodeError("Los ejemplos de Nexo cambiaron. Usá los archivos originales del proyecto.")
    return rows


def _prepare():
    if not weights.ready():
        raise NodeError("Falta el modelo de Nexo o está dañado. Ejecutá ./nexo.sh setup.")
    try:
        verify_config()
    except (OSError, ValueError):
        raise NodeError("La versión local del modelo o del tokenizador es incorrecta. "
                        "Actualizá Nexo y revisá los archivos de Qwen.") from None
    train, evaluation = _rows("train"), _rows("eval")
    model = Model()
    if model.initial.shape != (_SIZE,) or model.initial.dtype != np.dtype("<f4") or model.initial.any():
        raise NodeError("El modelo local no coincide con esta versión de Nexo.")
    return model, train, evaluation


def _decode(adapter):
    if adapter is None:
        return np.zeros(_SIZE, dtype="<f4")
    if not isinstance(adapter, str) or len(adapter) != 4 * ((_SIZE * 4 + 2) // 3):
        raise NodeError("Tamaño de ajuste incorrecto.")
    try:
        raw = base64.b64decode(adapter, validate=True)
        values = np.frombuffer(raw, dtype="<f4")
        if values.shape != (_SIZE,) or not np.isfinite(values).all():
            raise ValueError
    except ValueError:
        raise NodeError("El ajuste recibido no es válido.") from None
    return values.copy()


def compute(model, train, evaluation, job):
    if not isinstance(job, dict):
        raise NodeError("La tarea no es válida.")
    # Old coordinators omit the handshake. An explicit null or partial pair is invalid.
    if "corpus" in job and job["corpus"] != _DIGESTS:
        raise NodeError("Los ejemplos de esta Mac no coinciden con los de la tarea. Actualizá Nexo.")
    if "revision" in job and job["revision"] != weights.REVISION:
        raise NodeError("La versión del modelo no coincide con la de la tarea. Actualizá Nexo.")
    lease, kind, step = (job.get(k) for k in ("lease", "kind", "round"))
    if (not isinstance(lease, str) or not re.fullmatch("[a-f0-9]{32}", lease)
            or kind not in ("train", "evaluate") or type(step) is not int
            or not (1 if kind == "train" else 0) <= step <= 8 or "adapter" not in job):
        raise NodeError("Revisá que tengas la misma versión de Nexo que el equipo.")
    passes = job.get("passes", 1)
    if type(passes) is not int or passes not in (1, 2, 5):
        raise NodeError("Cantidad de pasadas locales inválida.")
    if passes > 1 and (kind != "train" or "corpus" not in job or "revision" not in job):
        raise NodeError("Las pasadas adicionales requieren una tarea de entrenamiento verificada.")
    indices = job.get("indices")
    if kind == "train":
        if (not isinstance(indices, list) or not 1 <= len(indices) <= 160
                or any(type(i) is not int or not 0 <= i < len(train) for i in indices)
                or len(set(indices)) != len(indices)):
            raise NodeError("El lote de entrenamiento no es válido.")
        if (passes == 5 and len(indices) != 8) or (passes == 2 and len(indices) not in (8, 16, 24)):
            raise NodeError("Lote demasiado grande o incompleto para el trabajo local solicitado.")
        rows = [train[i] for i in indices]
        _say(f"Ronda {step} · Entrenando con {len(rows)} ejemplos.")
    else:
        if indices not in (None, []) or len(evaluation) != 40:
            raise NodeError("La evaluación requiere los 40 ejemplos reservados.")
        _say(f"Ronda {step} · Evaluando sobre 40 ejemplos.")
    adapter = _decode(job["adapter"])
    started = time.monotonic()
    result = dict(op="result", lease=lease)
    if kind == "train":
        if passes == 1:
            updated, loss = model.train(adapter, rows, step)
        else:
            # Repeat references to cached frozen-prefix outputs. Adam retains
            # its state over all local passes, then we return one adapter.
            _say(f"{passes} pasadas locales sobre el mismo lote.")
            batches = model.batches(model.training_order(rows))
            updated, loss = model.train_batches(adapter, batches * passes, step)
            result["passes"] = passes
        updated = np.asarray(updated, dtype="<f4")
        if updated.shape != (_SIZE,) or not np.isfinite(updated).all():
            raise NodeError("El modelo produjo un ajuste inválido.")
        result["adapter"] = base64.b64encode(updated.tobytes()).decode("ascii")
    else:
        metrics = model.evaluate(adapter, evaluation)
        correct, loss = metrics["correct"], metrics["loss"]
        if metrics["total"] != 40 or type(correct) is not int or not 0 <= correct <= 40:
            raise NodeError("El resultado de evaluación no es válido.")
        result["correct"] = correct
    if not math.isfinite(loss) or loss < 0:
        raise NodeError("El modelo produjo una pérdida inválida.")
    return dict(result, loss=float(loss), seconds=time.monotonic() - started)


def _post(client, body, timeout):
    with client.stream("POST", ENDPOINT, json=body, timeout=timeout, follow_redirects=False) as response:
        code = response.status_code
        if body["op"] == "leave":
            return
        if code == 409 and body["op"] in ("result", "heartbeat"):
            return None
        if code == 409 and body["op"] == "poll":
            raise _AtCapacity
        if code == 422 and body["op"] == "poll":
            raise NodeError("La versión del modelo o los ejemplos no coinciden con el coordinador. "
                            "Actualizá Nexo y ejecutá ./nexo.sh setup.")
        if code in (401, 403):
            raise NodeError("La invitación no es válida o venció. Pedí otra a quien coordina.")
        if code in (408, 429) or code >= 500:
            raise httpx.TransportError("Temporary failure")
        if code != 200:
            raise NodeError("Nexo rechazó el pedido. Revisá la sesión con quien coordina.")
        # A full Base64 adapter takes 349,528 bytes. No responses contain data files.
        raw = bytearray()
        for chunk in response.iter_bytes():
            if len(raw) + len(chunk) > 360000:
                raise NodeError("La respuesta de Nexo supera el tamaño permitido.")
            raw.extend(chunk)
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict) or (body["op"] == "heartbeat" and data.get("accepted") is not True):
                raise ValueError
            return data
        except (ValueError, RecursionError):
            raise NodeError("No se pudo leer la respuesta de Nexo.") from None


@contextmanager
def _heartbeat(client, node, job, deadline):
    """Renew only the assigned lease. Heartbeats never extend our own deadline."""
    if not isinstance(job, dict) or "pulse" not in job:
        yield None
        return
    pulse, lease = job["pulse"], job.get("lease")
    if (type(pulse) is not int or not 3 <= pulse <= 15
            or not isinstance(lease, str) or not re.fullmatch("[a-f0-9]{32}", lease)):
        raise NodeError("Nexo devolvió una reserva de trabajo inválida.")
    stop, expired = Event(), Event()
    message = dict(op="heartbeat", id=node, lease=lease)

    def renew():
        next_tick = time.monotonic() + pulse
        while next_tick < deadline:
            if stop.wait(max(0, next_tick - time.monotonic())):
                return
            now = time.monotonic()
            if now >= deadline or stop.is_set():
                return
            next_tick = now + pulse
            try:
                # One bounded request per tick. Never retry a missed heartbeat
                # immediately or block the foreground result upload on it.
                if _post(client, message, min(2, deadline - now)) is None:
                    expired.set()
                    return
            except (NodeError, httpx.HTTPError, OSError):
                continue

    thread = Thread(target=renew, name="nexo-cloud-heartbeat", daemon=True)
    thread.start()
    try:
        yield expired
    finally:
        stop.set()
        thread.join()


def _pause(seconds, deadline, expired=None):
    # Stagger idle workers and retries. Never sleep past the idle or lease deadline.
    delay = min(10, max(.5, seconds) * (1 + secrets.randbelow(101) / 1000))
    delay = max(0, min(delay, deadline - time.monotonic()))
    if expired is None:
        time.sleep(delay)
    else:
        expired.wait(delay)


def _send(client, body, deadline, expired=None):
    # Retry the same lease and result unchanged if the receipt was lost.
    conflicts = failures = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or (expired is not None and expired.is_set()):
            return None
        try:
            return _post(client, body, min(15, remaining))
        except _AtCapacity:
            if conflicts >= 6:
                raise NodeError("El equipo sigue completo. Volvé a abrir Nexo cuando se libere un lugar.") from None
            if not conflicts:
                _say("El equipo está completo. Esperando un lugar…")
            _pause(2**min(conflicts, 3), deadline)
            conflicts += 1
        except httpx.TransportError:
            if time.monotonic() >= deadline or (expired is not None and expired.is_set()):
                return None
            if failures >= 2:
                raise NodeError("Se perdió la conexión. Revisá Internet y volvé a abrir Nexo.") from None
            _say("Se interrumpió la conexión. Reintentando…")
            _pause(2**failures, deadline, expired)
            failures += 1


def run(client, model, train, evaluation, *, idle_timeout=300):
    if not 0 < idle_timeout < math.inf:
        raise NodeError("El tiempo de espera debe ser positivo.")
    node = secrets.token_hex(16)
    poll = dict(op="poll", id=node, revision=weights.REVISION, corpus=_DIGESTS, maxPasses=5, heartbeat=True)
    deadline = time.monotonic() + idle_timeout
    waiting = False
    try:
        while time.monotonic() < deadline:
            received = _send(client, poll, deadline)
            if received is None:
                break
            if "job" not in received:
                raise NodeError("No se pudo verificar la tarea de Nexo.")
            if received["job"] is None:
                state = received.get("status")
                if state in ("completed", "stopped"):
                    _say("Entrenamiento completo." if state == "completed" else "El equipo detuvo el entrenamiento.")
                    return state
                delay = received.get("wait")
                if (state not in ("idle", "training", "evaluating")
                        or type(delay) not in (int, float) or not 0 <= delay <= 1e6):
                    raise NodeError("Nexo devolvió un estado de espera inválido.")
                if not waiting:
                    _say("Tu Mac está conectada. Esperando una tarea…")
                    waiting = True
                _pause(delay, deadline)
                continue
            expires = time.monotonic() + _LEASE_SECONDS
            with _heartbeat(client, node, received["job"], expires) as expired:
                result = compute(model, train, evaluation, received["job"])
                answer = _send(client, dict(result, id=node), expires, expired)
            if answer is None:
                _say("La tarea se cerró. Consultando si hay más trabajo…")
            elif answer.get("accepted") is True and type(answer.get("duplicate", False)) is bool:
                if answer.get("duplicate"):
                    _say("Nexo confirmó que ya había recibido tu aporte. Se cuenta una sola vez.")
                else:
                    _say("Nexo recibió tu aporte.")
            else:
                raise NodeError("Nexo no confirmó la recepción del aporte.")
            waiting = False
            deadline = time.monotonic() + idle_timeout
        _say("Se agotó el tiempo de espera sin recibir trabajo. Tu Mac se desconectó.")
        return "timeout"
    finally:
        with suppress(httpx.HTTPError, OSError):
            _post(client, dict(op="leave", id=node), 3)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aportar esta Mac a un entrenamiento de Nexo.")
    parser.add_argument("--idle-timeout", type=float, default=300, help="Segundos sin recibir tareas.")
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    _say("Nexo · Aportar mi Mac. Usá Ctrl+C para salir.")
    _say("Los ejemplos ficticios quedan en tu Mac. Se envían los ajustes y las métricas a Nexo.")
    return contribute(_invitation(), idle_timeout=args.idle_timeout,
                      validation=os.environ.pop("NEXO_VERIFY_TEAM", "") == "1")


def contribute(code, *, idle_timeout=300, validation=False):
    """Run a single cloud session with an in-memory invitation."""
    code = validate_invitation(code)
    headers = {"Authorization": f"Bearer {code}", "Accept-Encoding": "identity"}
    if validation:
        headers["X-Nexo-Validation"] = "1"
    _say("Verificando los ejemplos y cargando Qwen en esta Mac…")
    model, train, evaluation = _prepare()
    with httpx.Client(headers=headers, trust_env=False, follow_redirects=False, timeout=15) as client:
        return run(client, model, train, evaluation, idle_timeout=idle_timeout)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        _say("\nAporte detenido.")
    except NodeError as exc:
        sys.exit(str(exc))
    except Exception:
        sys.exit("No se pudo completar el aporte. Revisá el entorno local y la conexión.")
