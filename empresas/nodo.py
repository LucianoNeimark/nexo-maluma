"""Participante de un solo grupo de confianza. Nunca envía ejemplos locales."""
import argparse
import getpass
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import httpx

if __package__:
    from . import red
else:
    import red


LABELS = ("envios", "pagos", "cuenta", "devoluciones")
MAX_BYTES = 1_048_576


def validate_rows(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 160:
        raise ValueError("Se requieren entre 1 y 160 ejemplos.")
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"text", "label"}
                or row["label"] not in LABELS or not isinstance(row["text"], str)
                or not row["text"].strip() or len(row["text"]) > 300):
            raise ValueError("Revisá el formato de los ejemplos.")
        row["text"].encode("utf-8")
    return rows


def local_data(path, mode):
    if path is None:
        return None
    if mode != "federated":
        raise ValueError("Solo el modo federado admite un archivo propio.")
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError
        return validate_rows([json.loads(line) for line in raw.splitlines()])
    except (OSError, ValueError, RecursionError):
        raise ValueError("Revisá el archivo local de ejemplos federados.") from None


def train(model, job, slot, mode, local=None):
    fields = {"id", "round", "slot", "mode", "adapter"}
    if mode == "private":
        fields.add("rows")
    elif mode == "community":
        fields.add("digest")
    if (mode not in red.NAMES or type(slot) is not int or slot not in range(3)
            or not isinstance(job, dict) or set(job) != fields or job["mode"] != mode
            or type(job["slot"]) is not int or job["slot"] != slot
            or not isinstance(job["id"], str) or not re.fullmatch("[0-9a-f]{32}", job["id"])
            or type(job["round"]) is not int or not 1 <= job["round"] <= 12
            or (local is not None and mode != "federated")):
        raise ValueError("Trabajo incompatible con este nodo.")
    if mode == "community" and job["digest"] != red.DIGESTS[slot]:
        raise ValueError("Lote comunitario no autorizado.")
    weights = red.decode(job["adapter"]).copy()
    if mode == "private":
        rows = job["rows"]
    else:
        rows = local if local is not None else red.shard(slot)
    updated, loss = model.train(weights, validate_rows(rows), job["round"])
    if updated.shape != weights.shape or not math.isfinite(loss) or loss < 0:
        raise ValueError("El entrenamiento produjo un resultado inválido.")
    adapter = red.encode(updated)
    red.decode(adapter)
    return {"id": job["id"], "round": job["round"], "slot": slot,
            "adapter": adapter, "samples": len(rows)}


def post(client, endpoint, body):
    """Retry the same submission after transient errors, without retraining."""
    delay = 0.25
    while True:
        try:
            with client.stream("POST", endpoint, json=body) as response:
                status = response.status_code
                if status == 200:
                    if endpoint == "/worker/result":
                        return status, None
                    raw = bytearray()
                    for block in response.iter_bytes():
                        if len(raw) + len(block) > MAX_BYTES:
                            raise ValueError("Respuesta demasiado grande.")
                        raw.extend(block)
                    return status, json.loads(raw)
                if status in (204, 409, 410):
                    return status, None
                if status == 422 and endpoint == "/worker/poll":
                    raise ValueError("No coinciden el puesto, la modalidad o el origen de los datos.")
                if status < 500 and status not in (408, 429):
                    raise ValueError("El coordinador rechazó la solicitud.")
        except httpx.TransportError:
            pass
        time.sleep(delay)
        delay = min(delay * 2, 5)


def run(client, model, slot, mode, *, local=None, once=False):
    participated = False
    while True:
        status, job = post(client, "/worker/poll", {
            "slot": slot, "mode": mode, "local_data": local is not None,
        })
        if status == 200:
            participated = True
            result = train(model, job, slot, mode, local)
            status, _ = post(client, "/worker/result", result)
            if status in (200, 204):
                continue
        if status == 410 and once and participated:
            return
        time.sleep(0.25)


def private_url(value):
    from nexo.worker import coordinator_url

    url = coordinator_url(value)
    if ipaddress.ip_address(httpx.URL(url).host).version != 4:
        raise ValueError("Usá una IPv4 privada.")
    return url


def main():
    token = os.environ.pop("NEXO_NODE_TOKEN", "")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--slot", type=int, choices=range(1, 4), required=True)
    parser.add_argument("--mode", choices=red.NAMES, required=True)
    parser.add_argument("--once", action="store_true", help="Salir al cierre del entrenamiento.")
    parser.add_argument("--local-data", type=Path, help="JSONL local para el modo federado.")
    args = parser.parse_args()
    if args.mode == "federated" and not args.local_data:
        print("Modo de demostración. Se usará la partición ficticia del puesto.", flush=True)
    from motor import prepare
    prepare()
    url = private_url(args.url)
    local = local_data(args.local_data, args.mode)
    if not token and sys.stdin.isatty():
        token = getpass.getpass("Clave del nodo: ")
    if not re.fullmatch(r"[!-~]{32,}", token):
        parser.error("Indicá la clave del nodo con al menos 32 caracteres.")
    from nexo.model import Model
    with httpx.Client(base_url=url, trust_env=False, timeout=10, follow_redirects=False,
                      headers={"Authorization": f"Bearer {token}",
                               "Accept-Encoding": "identity"}) as client:
        run(client, Model(), args.slot - 1, args.mode, local=local, once=args.once)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Nodo desconectado.")
    except Exception:
        sys.exit("No se pudo completar la tarea. Revisá la red, la clave, el modo y los datos.")
