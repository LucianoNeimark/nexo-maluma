"""One app connection per subprocess. stdin stays open as the session lease."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import select
import signal
import sys
import threading

# Isolated Python (-I) does not search the working directory or user site.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexo import weights, worker


def read_settings(stream, location=None):
    """Parse only the fields of the native app protocol, never a URL or shell command."""
    try:
        line = stream.readline(8193)
        if not line.endswith(b"\n") or len(line) > 8192:
            raise ValueError
        fields = json.loads(line.decode("utf-8"))
        ip, token, name = (fields[k].strip() for k in ("ip", "token", "name"))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise worker.WorkerError("Completá la IP y la clave del coordinador.") from None

    try:
        host, sep, port = ip.partition(":")
        address = ipaddress.IPv4Address(host)
        if not sep:
            port = "8766"
        if not re.fullmatch("[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
            raise ValueError
        url = worker.coordinator_url(f"http://{address}:{int(port)}")
    except (ValueError, argparse.ArgumentTypeError):
        raise worker.WorkerError("Usá la IPv4 privada del coordinador en la VPN.") from None

    if not re.fullmatch(r"[!-~]+", token):
        raise worker.WorkerError("Revisá la clave del coordinador.")
    if not 1 <= len(name) <= 36 or not name.isprintable() or re.search("[<>]", name):
        raise worker.WorkerError("El nombre del nodo es inválido.")
    if location is not None and isinstance(fields.get("zone"), str):
        # The native client includes this field only when sharing is enabled.
        location["zone"] = fields["zone"]
    return url, token, name


def accept_area(packet, location):
    """Read at most one optional coarse update, after the initial opt-in."""
    if "zone" not in location or len(packet) > 80:
        return
    from nexo.region import device_area
    try:
        area = json.loads(packet)["area"]
    except (ValueError, TypeError, KeyError):
        return
    if device_area(area):
        location["area"] = area


def watch_parent(pid, location):
    # Stop even during an expensive model load, GPU step or network retry.
    # Read the raw fd instead of locking a buffered reader during interpreter exit.
    pending = b""
    while os.getppid() == pid:
        readable, _, _ = select.select([0], [], [], 1)
        if not readable:
            continue
        chunk = os.read(0, 256)
        if not chunk:
            break
        if pending is not None:
            pending += chunk
            if b"\n" in pending:
                accept_area(pending.split(b"\n", 1)[0], location)
                pending = None
            elif len(pending) > 80:
                pending = None
    os.kill(os.getpid(), signal.SIGTERM)


def emit(event, message):
    print(json.dumps({"event": event, "message": message}), flush=True)


def emit_network(snapshot):
    print(json.dumps({"event": "network", "message": "", "snapshot": snapshot},
                     allow_nan=False, separators=(",", ":")), flush=True)


def main():
    parent = os.getppid()
    try:
        location = {}
        # Do not prefetch the next frame. The supervisor also watches this fd for EOF.
        url, token, name = read_settings(sys.stdin.buffer.raw, location)
        threading.Thread(target=watch_parent, args=(parent, location), daemon=True).start()
        emit("loading", "Verificando y cargando Qwen en esta Mac…")
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
        if not weights.ready():
            raise worker.WorkerError("Falta el modelo o está dañado. Volvé a copiar la app.")
        from nexo.model import Model

        worker.connect(Model(), url, token, name, notify=emit, location=location,
                       on_snapshot=emit_network)
        return 0
    except worker.WorkerError as exc:
        emit("error", str(exc))
    except Exception:
        # Exceptions from a third-party library may include untrusted input.
        emit("error", "No se pudo ejecutar el nodo. Revisá la app y la memoria disponible.")
    return 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    sys.exit(main())
