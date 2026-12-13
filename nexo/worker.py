"""Nodo voluntario de Nexo. El proceso se cierra con Ctrl+C."""
import argparse
import base64
import getpass
import hashlib
import ipaddress
import math
import os
import platform
import re
import secrets
import stat
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .weights import REVISION


PRIVATE_NETWORKS = tuple(map(ipaddress.ip_network, (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "100.64.0.0/10", "::1/128", "fc00::/7",
)))
HEARTBEAT_SECONDS = 2.0
CONTRIBUTIONS_HEADER = "X-Nexo-Contributions"
MAX_CONTRIBUTIONS_BYTES = 1536


class Contribution(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    slot: int = Field(ge=1, le=8)
    mine: bool
    status: Literal["ready", "training", "done", "offline"]
    samples: int = Field(ge=0, le=1_000_000)
    seconds: float = Field(ge=0, le=604_800)


class ContributionSnapshot(BaseModel):
    """Anonymous, accepted work in the current round of the support classifier."""
    model_config = ConfigDict(strict=True, extra="forbid")

    phase: Literal["idle", "training", "evaluating", "completed", "stopped", "failed"]
    round: int = Field(ge=0, le=12)
    rounds: int = Field(ge=1, le=12)
    nodes: list[Contribution] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def consistent(self):
        if (self.round > self.rounds or sum(n.mine for n in self.nodes) != 1
                or len({n.slot for n in self.nodes}) != len(self.nodes)):
            raise ValueError("Estado de red inválido.")
        return self


def read_contributions(value):
    # Older coordinators omit the header. Optional telemetry must never veto a job.
    if not value or len(value) > MAX_CONTRIBUTIONS_BYTES or not value.isascii() or not value.isprintable():
        return None
    try:
        return ContributionSnapshot.model_validate_json(value).model_dump()
    except (ValidationError, ValueError, OverflowError, RecursionError):
        return None


def _write_private(path, data):
    """Never truncate a user file or follow an existing symlink."""
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


class NodeCredentials:
    """A credential identifies an installation across worker restarts.

    Keep only verifiers on the coordinator. Read them on each request so that
    revocation by a separate local CLI takes effect without a server restart.
    """

    def __init__(self, root: Path, token: str):
        self.directory = Path(root) / ".node-credentials"
        self.legacy = f"Bearer {token}".encode() if token else None
        required = os.environ.get("NEXO_REQUIRE_NODE_KEYS", "0")
        if required not in ("0", "1"):
            raise ValueError("NEXO_REQUIRE_NODE_KEYS debe ser 0 o 1.")
        self.required = required == "1"

    def _record(self, identity):
        if not re.fullmatch("[a-f0-9]{32}", identity):
            raise ValueError("Identificador de nodo inválido.")
        info = self.directory.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077):
            raise ValueError("El directorio de credenciales debe ser privado y del usuario.")
        return self.directory / identity

    def issue(self, output: Path) -> str:
        """Write the one-time handoff file and return only the public identity."""
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        identity = secrets.token_hex(16)
        key = f"nexo_{identity}.{secrets.token_urlsafe(32)}".encode()
        record = self._record(identity)
        if self.directory.resolve() in output.resolve().parents:
            raise ValueError("Guardá la clave fuera del registro de credenciales.")
        _write_private(record, hashlib.sha256(key).digest())
        try:
            _write_private(output, key + b"\n")
        except BaseException:
            record.unlink(missing_ok=True)
            raise
        return identity

    def revoke(self, identity: str) -> None:
        self._record(identity).unlink()

    def authenticate(self, authorization: str, *, vpn: bool = True) -> str | None:
        if (self.legacy and not (vpn and self.required)
                and secrets.compare_digest(authorization.encode(), self.legacy)):
            return "legacy"
        m = re.fullmatch(r"Bearer nexo_([a-f0-9]{32})\.[A-Za-z0-9_-]{43}", authorization)
        if not m:
            return None
        identity = m[1]
        try:
            fd = os.open(self._record(identity), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                info = os.fstat(fd)
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or info.st_mode & 0o077):
                    return None
                expected = os.read(fd, 33)
            finally:
                os.close(fd)
        except (OSError, ValueError):
            return None
        provided = hashlib.sha256(authorization[7:].encode()).digest()
        return identity if secrets.compare_digest(expected, provided) else None


def _credentials_cli(argv):
    from .weights import ROOT

    parser = argparse.ArgumentParser(prog="python -m nexo.worker credentials")
    commands = parser.add_subparsers(dest="action", required=True)
    issue = commands.add_parser("issue", help="Crear una clave para un equipo")
    issue.add_argument("--output", type=Path, required=True, help="Archivo privado nuevo")
    revoke = commands.add_parser("revoke", help="Revocar una clave por ID")
    revoke.add_argument("id")
    args = parser.parse_args(argv)
    registry = NodeCredentials(Path(os.environ.get("NEXO_RUNS", ROOT / "runs")), "")
    try:
        if args.action == "issue":
            print("Clave guardada. ID de nodo", registry.issue(args.output))
        else:
            registry.revoke(args.id)
            print("Credencial revocada.")
    except FileExistsError:
        parser.error("El archivo ya existe. Usá una ruta nueva.")
    except OSError:
        parser.error("Verificá NEXO_RUNS, los permisos, la ruta y el ID de nodo.")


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


@contextmanager
def _heartbeat(client, lease, stopping):
    """Renew only a currently computing attempt. Old coordinators return 404."""
    if client is None:
        yield
        return
    finished = threading.Event()

    def renew():
        while not finished.wait(HEARTBEAT_SECONDS):
            if stopping and stopping.is_set():
                return
            try:
                with client.stream("POST", "/worker/heartbeat", json=lease,
                                   timeout=1.5, follow_redirects=False) as response:
                    if response.status_code not in (200, 204, 408, 429) and response.status_code < 500:
                        return
            except httpx.TransportError:
                continue

    thread = threading.Thread(target=renew, name="nexo-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()


def train(model, payload: bytes, node_id: str, notify=console, *, client=None, stopping=None) -> dict:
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
    lease = {"id": node_id, "run": job.run, "round": job.round}
    with _heartbeat(client, lease, stopping):
        updated, loss = model.train(weights, [r.model_dump() for r in job.rows], job.round)
    elapsed = time.monotonic() - started
    updated = np.asarray(updated, dtype="<f4")
    if (updated.shape != weights.shape or not np.isfinite(updated).all()
            or not math.isfinite(loss) or loss < 0):
        raise WorkerError("El entrenamiento produjo un resultado inválido.")

    return {
        **lease,
        "adapter": base64.b64encode(updated.tobytes()).decode("ascii"),
        "loss": float(loss), "seconds": elapsed,
    }


def post(client, endpoint, body, limit, stopping=None, notify=console, *, headers=None, on_snapshot=None):
    """Retry the same payload on transient failures, never retraining a sent update."""
    delay = 0.65
    while not (stopping and stopping.is_set()):
        try:
            with client.stream("POST", endpoint, json=body, headers=headers) as response:
                code = response.status_code
                if on_snapshot is not None and endpoint == "/worker/poll" and code in (200, 204):
                    snapshot = read_contributions(response.headers.get(CONTRIBUTIONS_HEADER))
                    if snapshot is not None:
                        on_snapshot(snapshot)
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


def location_headers(location):
    """Send only the opted-in hint on authenticated polls, not on model updates."""
    if not location:
        return {}
    from .node_location import zone_location
    from .region import device_area

    area = location.get("area")
    if device_area(area):
        return {"X-Nexo-Area": area}
    zone = location.get("zone")
    if zone_location(zone):
        return {"X-Nexo-Timezone": zone}
    return {}


def run(model, client, name, stopping=None, notify=console, *, location=None, on_snapshot=None):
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
        headers = location_headers(location)
        if on_snapshot is not None:
            headers[CONTRIBUTIONS_HEADER] = "1"
        payload = post(client, "/worker/poll", node, limit, stopping, network_event,
                       headers=headers, on_snapshot=on_snapshot)
        if stopping and stopping.is_set():
            return
        if payload is None:
            if not registered:
                notify("ready", f"{node['chip']} · Esperando el próximo entrenamiento.")
                registered = True
            time.sleep(0.65)
            continue
        result = train(model, payload, node["id"], notify, client=client, stopping=stopping)
        accepted = post(client, "/worker/result", result, 8192, stopping, network_event)
        if stopping and stopping.is_set():
            return
        registered = True
        if accepted is None:
            notify("ready", "Ronda cerrada. Se descarta el resultado local.")
        else:
            notify("sent", f"Ronda {result['round']} · {result['seconds']:.2f} s "
                           f"· pérdida {result['loss']:.3f}")


def connect(model, url, token, name, stopping=None, notify=console, *, location=None, on_snapshot=None):
    with httpx.Client(base_url=url, timeout=10, trust_env=False, follow_redirects=False,
                      headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}) as client:
        run(model, client, name, stopping, notify=notify, location=location, on_snapshot=on_snapshot)


def main():
    if sys.argv[1:2] == ["credentials"]:
        return _credentials_cli(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=coordinator_url, default="http://127.0.0.1:8765",
                        help="Dirección privada del coordinador en la VPN")
    parser.add_argument("--name", default="Nodo-01", help="Nombre visible del nodo")
    parser.add_argument("--share-location", action="store_true",
                        help="Compartir con el coordinador la ciudad de referencia del huso horario.")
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

    location = None
    if args.share_location:
        from .node_location import detect_zone
        location = {"zone": detect_zone()}
    connect(Model(), args.url, token, name, location=location)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Nodo desconectado.")
    except ValueError as exc:
        sys.exit(str(exc))
