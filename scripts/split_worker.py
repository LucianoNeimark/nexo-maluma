"""Run one Qwen stage on a trusted Mac. The client opens every connection."""
import argparse
import getpass
import os
import re
import sys
import uuid
from contextlib import suppress
from pathlib import Path

import httpx

from nexo.pipeline.transport import (
    FAST_WIRE, MAX_FRAME, MIME, NAME, _COMPACT_MAGIC, identity, machine_id, pack_frame, unpack_frame,
)
from nexo.worker import coordinator_url


def exchange(client, meta, arrays):
    compact = meta.get("wire") == FAST_WIRE
    frame = pack_frame(meta, arrays, compact=compact)
    with client.stream("POST", "/pipeline/v1", content=frame) as response:
        if response.status_code == 204:
            return None
        if response.status_code != 200:
            raise ConnectionError(f"Coordinador no disponible (HTTP {response.status_code}).")
        length = response.headers.get("content-length", "")
        if (response.headers.get("content-type") != MIME
                or response.headers.get("content-encoding", "identity") != "identity"
                or not re.fullmatch(r"[0-9]{1,9}", length) or int(length) > MAX_FRAME):
            raise ValueError("Respuesta inválida.")
        data = bytearray()
        for chunk in response.iter_bytes():
            if len(data) + len(chunk) > int(length):
                raise ValueError("Respuesta demasiado grande.")
            data.extend(chunk)
        if len(data) != int(length):
            raise ValueError("Respuesta incompleta.")
        envelope, tensors = unpack_frame(data, compact=compact)
        if data.startswith(_COMPACT_MAGIC) and envelope.get("wire") != FAST_WIRE:
            raise ValueError("Respuesta compacta sin confirmación del servidor.")
        return envelope, tensors


def serve(client, name, handler):
    peer = {"name": name, "session": uuid.uuid4().hex, "machine": machine_id()}
    poll = {**peer, "kind": "poll"}
    if os.getenv("NEXO_SPLIT_WIRE") != "legacy":
        poll["wire"] = FAST_WIRE
    active = False
    job = None
    try:
        while True:
            if job is None:
                job = exchange(client, poll, {})
            if not active:
                print(f"{name} conectado. Ctrl+C para salir.", flush=True)
                active = True
            if job is None:
                continue
            envelope, arrays = job
            meta, rpc = envelope.get("input"), envelope.get("id")
            if not isinstance(rpc, str) or not re.fullmatch(r"[0-9a-f]{32}", rpc):
                raise ValueError("Identificador inválido.")
            key = {**identity(meta), "id": rpc}
            try:
                output, tensors = handler.execute(meta, arrays)
            except Exception:
                # Never include raw data, paths or credentials in remote errors.
                exchange(client, {**peer, "kind": "error", "key": key}, {})
                raise ConnectionError("La etapa rechazó la operación.") from None
            result = {**peer, "kind": "result", "key": key, "output": output}
            if "wire" in poll and envelope.get("wire") == FAST_WIRE:
                result["wire"] = FAST_WIRE
            # A legacy server returns 204 and gets a normal poll next time.
            del job, arrays
            job = exchange(client, result, tensors)
            del tensors
            if job is not None and "wire" not in result:
                raise ValueError("Trabajo no negociado en una respuesta.")
    finally:
        if active:
            with suppress(httpx.HTTPError, ConnectionError, ValueError):
                exchange(client, {**peer, "kind": "leave"}, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=coordinator_url, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--replica-dir", type=Path, default=Path("runs/pipeline-replica"))
    args = parser.parse_args()
    if not NAME.fullmatch(args.name):
        parser.error("Usá de 1 a 36 letras ASCII, dígitos o guiones para el nodo.")
    token = os.environ.pop("NEXO_TOKEN", "")
    if not token and sys.stdin.isatty():
        token = getpass.getpass("Clave del coordinador: ")
    if not re.fullmatch(r"[!-~]+", token):
        parser.error("Ingresá la clave del coordinador o definí NEXO_TOKEN.")
    from nexo.pipeline.runtime import Handler

    headers = {"Authorization": f"Bearer {token}", "Content-Type": MIME, "Accept-Encoding": "identity"}
    with httpx.Client(base_url=args.url, headers=headers, timeout=20, trust_env=False,
                      follow_redirects=False) as client:
        serve(client, args.name, Handler(args.replica_dir))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Nodo desconectado.")
    except (ValueError, OSError, httpx.HTTPError):
        sys.exit("Nodo desconectado. Verificá clave, VPN, sesión y versión del motor.")
