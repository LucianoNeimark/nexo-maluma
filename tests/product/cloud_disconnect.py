"""Opt-in MLX recovery test for the isolated validation team.

.venv/bin/python -B tests/product/cloud_disconnect.py --run-private-test \
    --operator-file /path/to/private-key.txt

Runs two local MLX workers on one Mac. The time to reassignment is observed
locally, from SIGKILL to the survivor announcing the replacement batch.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
from tempfile import mkdtemp
from time import monotonic

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REMOTE = ROOT / "runs" / "remote"
ENDPOINT = "https://nexo-rondas.vercel.app/api/nexo"
ACTIVE = {"evaluating", "training"}
BATCH = re.compile(r"Ronda 2 · Entrenando con (\d+) ejemplos\.")


class TestFailure(Exception):
    """Only fixed diagnostics or numeric measurements go to the terminal."""


def check(ok, message):
    if not ok:
        raise TestFailure(message)


def log(text):
    print(text, flush=True)


def operator(path):
    check(path.suffix.lower() == ".txt" and path.is_file() and path.stat().st_size <= 128,
          "Usá un archivo .txt privado de operador.")
    key = path.read_text(encoding="utf-8").strip()
    check(re.fullmatch(r"nxo_[A-Za-z0-9_-]{43}", key), "Formato de clave inválido.")
    return key


async def post(client, op, **params):
    # Never replay a mutation after a timeout. Only reads are retried.
    attempts = 3 if op in {"state", "download"} else 1
    for attempt in range(attempts):
        try:
            response = await client.post(ENDPOINT, json={"op": op, "validation": True, **params})
            if response.status_code == 200:
                break
            check(response.status_code in (408, 429) or response.status_code >= 500,
                  f"Nexo rechazó {op} (HTTP {response.status_code}).")
        except httpx.TransportError:
            pass
        check(attempt + 1 < attempts, f"No se pudo confirmar {op}. Revisá el equipo privado.")
        await asyncio.sleep(attempt + 1)
    if op == "download":
        raw = response.content
        check(response.headers.get("content-type", "").split(";")[0] == "application/octet-stream"
              and len(raw) == 65536 * 4 and np.isfinite(np.frombuffer(raw, dtype="<f4")).all(),
              "El ajuste descargado no es válido.")
        return raw
    data = response.json()
    check(isinstance(data, dict), "Respuesta inesperada del agente.")
    if op == "state":
        check(data.get("validation") is True, "El agente no confirmó la partición privada. Se cancela.")
        check(data["run"] is None or re.fullmatch(r"[a-f0-9]{32}", data["run"]),
              "Identificador de corrida inválido.")
    return data


async def guarded(client, state, op, **params):
    check(state.get("validation") is True, "Falta la confirmación de la partición privada.")
    return await post(client, op, ifRun=state["run"], ifInviteUntil=state["inviteUntil"], **params)


def snapshot(state):
    # Preserve measurements, never server-supplied free text or node names.
    def metrics(value):
        if isinstance(value, dict):
            return {k: metrics(v) for k, v in value.items() if not isinstance(v, str)}
        if isinstance(value, list):
            return [metrics(v) for v in value if not isinstance(v, str)]
        return value

    data = metrics(state)
    data.update(run=state["run"], status=state["status"])
    if state.get("reason") in ("goal", "limit", "stopped"):
        data["reason"] = state["reason"]
    return data


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


async def backup(client, state):
    check(state["status"] in {"idle", "stopped", "completed"} and not state["queued"]
          and state["inviteUntil"] == 0 and not any(n["online"] or n["busy"] for n in state["nodes"]),
          "El equipo de validación tiene trabajo, una invitación o nodos activos.")
    backups = REMOTE / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(dir=backups, prefix="before-disconnect-"))
    write_json(folder / "state.json", snapshot(state))
    if state["available"]:
        (folder / "adapter.f32").write_bytes(await guarded(client, state, "download"))
    log("Estado anterior respaldado en " + str(folder.relative_to(ROOT)))


class Workers:
    def __init__(self):
        self.children = []
        self.watchers = []
        self.killed = None
        self.batches = []

    async def launch(self, code):
        env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG") if k in os.environ}
        env.update(NEXO_JOIN_CODE=code, NEXO_VERIFY_TEAM="1", PYTHONIOENCODING="utf-8")
        for _ in range(2):
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-B", "-u", "-m", "nexo.product.cloud_node", cwd=ROOT, env=env,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
            self.children.append(child)
            self.watchers.append(asyncio.create_task(self.watch(child)))

    async def watch(self, child):
        async for raw in child.stdout:
            match = BATCH.fullmatch(raw.decode("utf-8", "replace").strip())
            if not match:
                continue
            # No await between choosing the first receipt and sending SIGKILL.
            # Its finally block cannot send a graceful leave.
            if self.killed is None:
                child.kill()
                self.killed = child
                self.cut = monotonic()
                self.lost = int(match[1])
                log(f"Ronda 2 · proceso interrumpido al recibir {self.lost} ejemplos.")
            elif child is not self.killed:
                self.batches.append((int(match[1]), monotonic() - self.cut))
                if len(self.batches) == 2:
                    log(f"El otro proceso recibió el lote de reemplazo a los {self.batches[1][1]:.3f} s.")

    async def close(self):
        for child in self.children:
            if child.returncode is None:
                child.kill()
        await asyncio.gather(*(child.wait() for child in self.children))
        await asyncio.gather(*self.watchers, return_exceptions=True)

    def healthy(self):
        for watcher in self.watchers:
            if watcher.done():
                watcher.result()
        check(all(p.returncode is None for p in self.children if p is not self.killed),
              "Un proceso terminó antes de completar la prueba.")

    async def evidence(self):
        await asyncio.wait_for(asyncio.gather(*(p.wait() for p in self.children)), timeout=25)
        await asyncio.gather(*self.watchers)
        check(self.killed and self.killed.returncode == -signal.SIGKILL
              and all(p.returncode == 0 for p in self.children if p is not self.killed),
              "No se confirmó el corte de un solo proceso y la salida normal del otro.")
        check(len(self.batches) == 2 and self.batches[1][0] == self.lost
              and sum(n for n, _ in self.batches) == 160,
              "El proceso restante no recibió los dos lotes esperados.")
        return dict(signal="SIGKILL", round=2, lost_samples=self.lost,
                    survivor_batches=[n for n, _ in self.batches],
                    disconnect_to_reassignment_s=round(self.batches[1][1], 4))


async def wait_for_team(client, workers, previous, expires):
    deadline = monotonic() + 150
    while monotonic() < deadline:
        workers.healthy()
        state = await post(client, "state")
        check(state["run"] == previous and state["inviteUntil"] == expires
              and state["status"] not in ACTIVE, "Otro operador cambió el equipo de validación.")
        online = sum(n["online"] for n in state["nodes"])
        check(online <= 2, "Se conectó otro nodo al equipo.")
        if online == 2:
            check(state.get("verifiedNodes") == 2 and state.get("totalExamples") == 160,
                  "Los dos nodos deben verificar los mismos ejemplos antes de empezar.")
            workers.healthy()
            return state
        await asyncio.sleep(2)
    raise TestFailure("No se conectaron los dos procesos a tiempo.")


async def wait_for_result(client, workers, run, expires):
    deadline = monotonic() + 600
    while monotonic() < deadline:
        # A worker can finish while a state snapshot is in transit. If it has
        # already exited, get one final fresh snapshot before failing.
        exited = any(p.returncode is not None for p in workers.children if p is not workers.killed)
        state = await post(client, "state")
        check(state["run"] == run and state["inviteUntil"] == expires,
              "Cambió la corrida o la invitación de validación.")
        if state["status"] == "completed":
            return state
        check(state["status"] in ACTIVE, "Se detuvo la corrida antes de tiempo.")
        if exited:
            workers.healthy()
        await asyncio.sleep(2)
    raise TestFailure("La corrida no terminó a tiempo.")


async def cleanup(client, previous, run, expires):
    state = await post(client, "state")
    if state["inviteUntil"] != expires or state["run"] != (run or previous):
        raise TestFailure("Cambió la sesión. No se detuvo ni revocó una sesión ajena.")
    if state["status"] in ACTIVE:
        check(run is not None, "No se puede atribuir la corrida a esta prueba.")
        await guarded(client, state, "stop")
    await guarded(client, state, "revoke")
    log("Invitación privada revocada.")


async def exercise(client, rounds):
    initial = await post(client, "state")
    await backup(client, initial)
    previous = initial["run"]
    workers = Workers()
    run = None
    invitation = await guarded(client, initial, "invite")
    expires = invitation["expires"]
    check(type(expires) is int and expires > 0, "La invitación no tiene vencimiento válido.")
    try:
        check(re.fullmatch(r"nxw_[A-Za-z0-9_-]{43}", invitation["code"]), "Invitación inválida.")
        await workers.launch(invitation["code"])
        ready = await wait_for_team(client, workers, previous, expires)
        log(f"Dos procesos conectados en la misma Mac. Inicio de {rounds} rondas.")
        started = await guarded(client, ready, "start", rounds=rounds, target=0)
        check(started["rounds"] == rounds and started["run"] != previous and re.fullmatch("[0-9a-f]{32}", started["run"]),
              "No se confirmó el inicio de una corrida nueva.")
        run = started["run"]
        state = await wait_for_result(client, workers, run, expires)
        evidence = await workers.evidence()
        check(state["available"], "No hay un ajuste disponible al terminar.")
        raw = await guarded(client, state, "download")
        return state, evidence, raw
    finally:
        await workers.close()
        await cleanup(client, previous, run, expires)


def uninterrupted(model, train, evaluation, state, downloaded):
    """Recompute each partition once locally, without retries or network."""
    ordered = model.training_order(train)
    flat = model.initial.copy()
    errors = []
    for item in state["history"][1:]:
        sizes = item["sizes"]
        check(item["samples"] == sum(sizes) == len(ordered) == 160
              and all(n > 0 and n % 8 == 0 for n in sizes),
              "El reparto no cubrió el conjunto una sola vez.")
        offset = 0
        # Match the coordinator's double-precision weighted sum and float32 output.
        total = np.zeros(flat.shape, dtype=np.float64)
        for count in sizes:
            updated, _ = model.train(flat, ordered[offset:offset + count], item["round"])
            total += np.asarray(updated, dtype=np.float64) * count
            offset += count
        flat = (total / len(ordered)).astype("<f4")
        measured = model.evaluate(flat, evaluation)
        check(measured["correct"] == item["correct"]
              and math.isclose(measured["loss"], item["loss"], abs_tol=1e-5, rel_tol=1e-4),
              "La repetición local sin cortes no reprodujo una evaluación.")
        errors.append(abs(measured["loss"] - item["loss"]))
        if state["bestRound"] == item["round"]:
            check(np.array_equal(flat, downloaded),
                  "El mejor ajuste difiere de la repetición sin cortes.")
    return {"rounds": len(errors), "max_loss_difference": max(errors), "identical_weights": True}


def verify(state, evidence, raw):
    from nexo.product.cloud_node import _prepare

    folder = REMOTE / state["run"]
    folder.mkdir(mode=0o700)
    (folder / "adapter.f32").write_bytes(raw)
    history = state["history"]
    check(4 <= state["rounds"] == state["round"] <= 8 and state["target"] == 0
          and [item["round"] for item in history] == list(range(state["rounds"] + 1)),
          "Faltan evaluaciones de la base o de las rondas previstas.")
    expected = dict(samples=160, parts=2, attempts=3, reassigned=1)
    check(all(history[2].get(k) == v for k, v in expected.items()),
          "La ronda 2 no confirmó 160 ejemplos, dos lotes, tres intentos y una reasignación.")
    forecasts = [f for f in state["forecasts"] if f["round"] == 2]
    check(len(forecasts) == 1 and forecasts[0]["interrupted"] is True
          and forecasts[0]["actual"] is not None
          and sorted(forecasts[0]["sizes"]) == sorted(evidence["survivor_batches"]),
          "El pronóstico de la ronda 2 no refleja los lotes y la interrupción.")

    receipt = history[2]
    rows = receipt.get("measurements", [])
    check(len(rows) == 2 and rows[0]["slot"] == rows[1]["slot"]
          and [row["extra"] for row in rows] == [False, True]
          and [row["count"] for row in rows] == evidence["survivor_batches"]
          and all(row["passes"] == 1 for row in rows)
          and receipt["trainSeconds"] == forecasts[0]["actual"],
          "No se pudo verificar quién completó cada lote de la segunda ronda.")
    if receipt.get("earlyRescue"):
        log("El agente adelantó el relevo al detectar que faltaban dos señales.")
    model, train, evaluation = _prepare()
    flat = np.frombuffer(raw, dtype="<f4").copy()
    verified = model.evaluate(flat, evaluation)
    check(state["bestRound"] in range(1, state["rounds"] + 1), "No se identificó la mejor ronda.")
    best = history[state["bestRound"]]
    check(verified["total"] == best["total"] == 40 and verified["correct"] == best["correct"]
          and math.isclose(verified["loss"], best["loss"], abs_tol=1e-5, rel_tol=1e-4),
          "La evaluación local no coincide con el ajuste elegido.")
    adapter = folder / "adapter.safetensors"
    model.save(flat, adapter)
    check(np.array_equal(model.load(adapter), flat), "La conversión modificó los pesos.")
    reference = uninterrupted(model, train, evaluation, state, flat)
    log("Repetición local sin cortes · coinciden los pesos y las evaluaciones.")
    report = snapshot(state)
    report["reference"] = reference
    report.update(disconnect=evidence, adapter_sha256=hashlib.sha256(raw).hexdigest(),
                  local_eval={k: verified[k] for k in ("correct", "total", "loss")})
    write_json(folder / "report.json", report)
    log("Ronda 2 verificada · 160 ejemplos, dos lotes, tres intentos y una reasignación.")
    log(f"Ajuste verificado · {verified['correct']} de 40. Archivos en {folder.relative_to(ROOT)}.")


async def run(path, rounds):
    headers = {"Authorization": "Bearer " + operator(path), "X-Nexo-Validation": "1",
               "Accept-Encoding": "identity"}
    async with httpx.AsyncClient(headers=headers, timeout=20, trust_env=False,
                                 follow_redirects=False) as client:
        result = await exercise(client, rounds)
    verify(*result)


def main():
    parser = argparse.ArgumentParser(description="Prueba real de reasignación en el equipo privado de validación.",
                                     allow_abbrev=False)
    parser.add_argument("--operator-file", required=True, type=Path, help="Archivo .txt con la clave privada.")
    parser.add_argument("--rounds", type=int, choices=range(4, 9), default=4)
    parser.add_argument("--run-private-test", required=True, action="store_true",
                        help="Acepto iniciar MLX con dos procesos y cortar uno.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    try:
        asyncio.run(run(args.operator_file, args.rounds))
    except TestFailure as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit("Prueba interrumpida.")
    except Exception as exc:
        sys.exit("Falló la prueba privada (" + type(exc).__name__ + "). Revisá el equipo de validación.")


if __name__ == "__main__":
    main()
