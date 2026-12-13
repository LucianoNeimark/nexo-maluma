"""Nodo voluntario de Nexo. El proceso se cierra con Ctrl+C."""
import argparse
import base64
import getpass
import ipaddress
import math
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from typing import Literal

import httpx
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from .weights import REVISION


PRIVATE_NETWORKS = tuple(map(ipaddress.ip_network, (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "100.64.0.0/10", "::1/128", "fc00::/7",
)))


def coordinator_url(value: str) -> str:
    """Only send the bearer token to a literal local or VPN address."""
    try:
        url = httpx.URL(value)
        ip = ipaddress.ip_address(url.host)
        if (url.scheme in ("http", "https") and not url.userinfo
                and url.path == "/" and not url.query and not url.fragment
                and url.port != 0 and "%" not in url.host
                and any(ip in network for network in PRIVATE_NETWORKS)):
            return str(url).rstrip("/")
    except (httpx.InvalidURL, ValueError):
        pass
    raise argparse.ArgumentTypeError(
        "Usá una dirección local o IP privada de la VPN, por ejemplo http://100.90.0.1:8766"
    )


def chip_name() -> str:
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()[:60]
    return platform.machine()[:60]


class Sample(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    label: Literal["envios", "pagos", "cuenta", "devoluciones"]


class Job(BaseModel):
    run: str = Field(pattern="^[a-f0-9]{32}$")
    round: int = Field(ge=1, le=12)
    rows: list[Sample] = Field(min_length=1, max_length=160)
    adapter: str


class WorkerError(ValueError):
    """Static, user-facing protocol error. Never include raw payloads or credentials."""


def console(event, message):
    if event == "connecting":
        message += " · Ctrl+C para salir"
    elif event == "sent":
        message = "Aporte recibido · " + message
    if event != "ready":
        print(message, flush=True)


def train(model, payload: bytes, node_id: str, notify=console) -> dict:
    try:
        job = Job.model_validate_json(payload, strict=True)
        raw = base64.b64decode(job.adapter, validate=True)
    except (ValidationError, ValueError):
        raise WorkerError("El lote de entrenamiento es inválido.") from None
    if len(raw) != model.initial.nbytes:
        raise WorkerError("El tamaño del adaptador no coincide con el modelo.")
    weights = np.frombuffer(raw, dtype="<f4").copy()
    if not np.isfinite(weights).all():
        raise WorkerError("El adaptador recibido contiene valores no finitos.")

    notify("training", f"Ronda {job.round} · {len(job.rows)} ejemplos")
    started = time.monotonic()
    updated, loss = model.train(weights, [r.model_dump() for r in job.rows], job.round)
    elapsed = time.monotonic() - started
    updated = np.asarray(updated, dtype="<f4")
    if (updated.shape != weights.shape or not np.isfinite(updated).all()
            or not math.isfinite(loss) or loss < 0):
        raise WorkerError("El entrenamiento produjo un resultado inválido.")

    return {
        "id": node_id, "run": job.run, "round": job.round,
        "adapter": base64.b64encode(updated.tobytes()).decode("ascii"),
        "loss": float(loss), "seconds": elapsed,
    }


def post(client, endpoint, body, limit, stopping=None, notify=console):
    """Retry the same payload on transient failures, never retraining a sent update."""
    delay = 0.65
    while not (stopping and stopping.is_set()):
        try:
            with client.stream("POST", endpoint, json=body) as response:
                code = response.status_code
                if code == 200:
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        if len(data) + len(chunk) > limit:
                            raise WorkerError("Respuesta demasiado grande.")
                        data.extend(chunk)
                    return data
                if (endpoint == "/worker/poll" and code == 204) or (
                    endpoint == "/worker/result" and code == 409
                ):
                    return None
                if code in (401, 403):
                    raise WorkerError("Clave rechazada. Ingresá la clave actual del coordinador.")
                if code == 404:
                    raise WorkerError("Verificá la IP y el puerto de nodos del coordinador.")
                if code == 409:
                    raise WorkerError("Revisá la versión de Nexo y el límite de ocho nodos.")
                if code < 500 and code not in (408, 429):
                    raise WorkerError(f"El coordinador rechazó la solicitud (HTTP {code}).")
        except httpx.TransportError:
            pass
        notify("retry", f"Sin conexión. Revisá la VPN y la IP. Reintento en {delay:g} s.")
        time.sleep(delay)
        delay = min(5, delay * 2)


def run(model, client, name, stopping=None, notify=console):
    node = {"id": uuid.uuid4().hex, "name": name, "chip": chip_name(), "revision": REVISION}
    notify("connecting", f"{name} · {node['chip']} · Conectando…")
    registered = False

    def network_event(event, message):
        nonlocal registered
        if event == "retry":
            registered = False
        notify(event, message)

    # Base64 plus room for 160 short, JSON-escaped samples.
    limit = 4 * ((model.initial.nbytes + 2) // 3) + 600_000
    while not (stopping and stopping.is_set()):
        payload = post(client, "/worker/poll", node, limit, stopping, network_event)
        if stopping and stopping.is_set():
            return
        if payload is None:
            if not registered:
                notify("ready", f"{node['chip']} · Esperando el próximo entrenamiento.")
                registered = True
            time.sleep(0.65)
            continue
        result = train(model, payload, node["id"], notify)
        accepted = post(client, "/worker/result", result, 8192, stopping, network_event)
        if stopping and stopping.is_set():
            return
        registered = True
        if accepted is None:
            notify("ready", "Ronda cerrada. Se descarta el resultado local.")
        else:
            notify("sent", f"Ronda {result['round']} · {result['seconds']:.2f} s "
                           f"· pérdida {result['loss']:.3f}")


def connect(model, url, token, name, stopping=None, notify=console):
    with httpx.Client(base_url=url, timeout=10, trust_env=False, follow_redirects=False,
                      headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}) as client:
        run(model, client, name, stopping, notify=notify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=coordinator_url, default="http://127.0.0.1:8765",
                        help="Dirección privada del coordinador en la VPN")
    parser.add_argument("--name", default="Nodo-01", help="Nombre visible del nodo")
    args = parser.parse_args()
    name = args.name.strip()
    if not (1 <= len(name) <= 36 and name.isprintable() and not re.search("[<>]", name)):
        parser.error("Usá un nombre visible de 1 a 36 caracteres, sin < ni >.")
    token = os.environ.pop("NEXO_TOKEN", "")
    if not token and sys.stdin.isatty():
        token = getpass.getpass("Token del coordinador: ")
    if not re.fullmatch(r"[!-~]+", token):
        parser.error("Ingresá el token del coordinador o definí NEXO_TOKEN.")

    from .model import Model

    connect(Model(), args.url, token, name)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Nodo desconectado.")
    except ValueError as exc:
        sys.exit(str(exc))
