"""A single invitation prompt for the portable Mac participant."""
import getpass
import os
from pathlib import Path
import secrets
import stat
import sys
import warnings

from . import cloud_node


def _invitation():
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("Abrí Aportar.command en una Terminal interactiva.")
    with warnings.catch_warnings():
        # Refuse getpass's echoing fallback before it can read anything.
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass("Pegá tu código de Nexo (oculto) y presioná Enter > ").strip()
        except getpass.GetPassWarning:
            raise SystemExit("La Terminal no permite ocultar el código. No se inició la sesión.") from None


def _confirm():
    print("Continuá solo si confiás en quien coordina. Usá Ctrl+C para salir.")
    if input("Para usar esta Mac en el entrenamiento, escribí APORTAR > ").strip() != "APORTAR":
        raise SystemExit("Cancelado. No se inició la sesión.")


def _native_code():
    if not stat.S_ISFIFO(os.fstat(sys.stdin.fileno()).st_mode):
        raise SystemExit("Abrí Nexo para aportar desde la aplicación.")
    line = sys.stdin.buffer.readline(130)
    if (not 2 <= len(line) <= 129 or line[-1:] != b"\n"
            or not line.isascii() or line[:-1].strip() != line[:-1]):
        raise SystemExit("El código de invitación no es válido.")
    return line[:-1].decode("ascii")


def _private(code, native):
    from examples.product import swarm

    try:
        address, port, token = swarm.decode(code)
    except ValueError:
        raise SystemExit("El código privado no es válido. Pedí una nueva invitación.") from None
    print("Swarm privado · Tailscale")
    print("Esta Mac procesará capas de Qwen y compartirá con el equipo su capacidad, "
          "un identificador de arranque, tensores y partes del adaptador final.")
    print("Se abrirá un puerto temporal en Tailscale para compartir el adaptador.")
    if not native:
        _confirm()

    def endpoints():
        try:
            return swarm.tailnet_host(), swarm.tailnet_host(address)
        except Exception:
            raise SystemExit("Conectá Tailscale y revisá el acceso al equipo que coordina.") from None

    endpoints()
    if not swarm.ready():
        raise SystemExit("Falta el modelo o está dañado. Volvé a descomprimir el kit de Nexo.")
    info = dict(swarm.calibration("A", 24), name="N-" + secrets.token_hex(4))
    own, peer = endpoints()  # The VPN route may change during calibration.
    folder = Path.cwd() if native else swarm.session_folder()
    swarm.contribute(own, peer, port, token, info, folder, seed=True)
    return "completed" if (folder / "adapter.safetensors").is_file() else "incomplete"


def _run(native):
    for key in ("NEXO_JOIN_CODE", "NEXO_VERIFY_TEAM", "NEXO_TOKEN", "PYTHONHOME", "PYTHONPATH"):
        os.environ.pop(key, None)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1",
                      PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        code = _native_code() if native else _invitation()
        if code.startswith("nxw_"):
            code = cloud_node.validate_invitation(code)
            print("Nexo por Internet · nexo-rondas.vercel.app")
            print("Esta Mac usará Qwen y ejemplos ficticios del kit. "
                  "Enviará los ajustes del modelo y las métricas al coordinador.")
            if not native:
                _confirm()
            return cloud_node.contribute(code)
        if code.startswith("nexo1."):
            return _private(code, native)
        raise SystemExit("Código inválido. Usá una invitación que empiece con nxw_ o nexo1.")
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Aporte detenido.") from None
    except cloud_node.NodeError as exc:
        raise SystemExit(str(exc)) from None
    except Exception:
        # Network and subprocess exceptions may include private connection details.
        raise SystemExit("No se pudo completar el aporte. Revisá el kit y la conexión.") from None


def run_native():
    """The app confirms consent before spawning us in a new writable session directory."""
    try:
        return 0 if _run(native=True) == "completed" else 1
    except SystemExit as exc:
        print(str(exc), flush=True)
        return 1


def main():
    return _run(native=False)


if __name__ == "__main__":
    main()
