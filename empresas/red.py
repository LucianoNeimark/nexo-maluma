"""Rondas y aportes de los tres nodos de Nexo."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

NAMES = {
    "private": ("Equipo 1", "Equipo 2", "Equipo 3"),
    "federated": ("Tienda Sur", "Casa Río", "Punto Norte"),
    "community": ("Nodo 1", "Nodo 2", "Nodo 3"),
}
SHARDS = (54, 53, 53)
DIGESTS = (
    "508e57664b625e5be0c2ea32290aaa9269ad305efd508071d3110e2e166c65b9",
    "6478d66c221f5919d7599b5094d2e01cc610a671a234c14f66f5bc2b3c7f5fc6",
    "db01d0b2535ce34792c092010b1bc270fbe683d64fbac9363073b48f116be7be",
)
EVAL = "2e1cbdea08b517fac9e8e0293207efb4b9432fd579a2a4e083ee03bf8ee2a5d1"
DATA = Path(__file__).resolve().parent / "datos"
SIZE = 65536


def read_data(path, digest, count):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("El lote no coincide con los ejemplos ficticios autorizados.")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != count:
        raise ValueError("Cantidad incorrecta de ejemplos.")
    return rows


def shard(slot):
    return read_data(DATA / f"nodo-{slot+1}.jsonl", DIGESTS[slot], SHARDS[slot])


def validate_history(runs):
    """Check run identity and the three contributions without replaying old transfers."""
    seen = {}
    for run in runs:
        uid = run.get("id")
        if not isinstance(uid, str) or not uid:
            raise ValueError("Falta identificar un trabajo del historial.")
        if uid in seen:
            if seen[uid] != run:
                raise ValueError("Hay dos informes distintos para el mismo trabajo.")
            continue
        seen[uid] = run
        if run.get("status") != "completed" or run.get("mode") != "community":
            continue
        rounds, nodes = run.get("rounds"), run.get("nodes")
        if (type(rounds) is not int or not 1 <= rounds <= 12
                or not isinstance(nodes, list) or len(nodes) != len(SHARDS)):
            raise ValueError("Revisá las rondas y los nodos del informe.")
        # Early reports did not record the final round on each node.
        for node in nodes:
            if (not isinstance(node, dict) or type(node.get("round", rounds)) is not int
                    or node.get("round", rounds) != rounds):
                raise ValueError("Los aportes no coinciden con la ronda final.")


def encode(array):
    return base64.b64encode(np.asarray(array, dtype="<f4").tobytes()).decode("ascii")


def decode(value):
    if not isinstance(value, str) or len(value) != 4 * ((SIZE * 4 + 2) // 3):
        raise ValueError("Tamaño inválido.")
    weights = np.frombuffer(base64.b64decode(value, validate=True), dtype="<f4")
    if weights.size != SIZE or not np.all(np.isfinite(weights)) or np.max(np.abs(weights)) > 1:
        raise ValueError("Ajuste fuera de rango.")
    return weights


def job(run, slot, weights):
    # An explicit allowlist keeps project metadata, source and paths out of jobs.
    task = {"id": run["id"], "round": run["round"], "mode": run["mode"],
            "slot": slot, "adapter": encode(weights)}
    if run["mode"] == "private":
        task["rows"] = shard(slot)
    elif run["mode"] == "community":
        task["digest"] = DIGESTS[slot]
    elif run["mode"] != "federated":
        raise ValueError("Modalidad desconocida.")
    return task


def aggregate(updates, counts=SHARDS):
    if len(counts) != len(SHARDS) or set(updates) != set(range(len(counts))):
        raise ValueError("Faltan aportes.")
    if any(type(n) is not int or not 1 <= n <= 160 for n in counts):
        raise ValueError("Cantidad de ejemplos inválida.")
    return np.average([updates[i] for i in range(len(counts))], axis=0,
                      weights=counts).astype("<f4")
