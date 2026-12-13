"""Single-writer adapter history. Use a dedicated directory per experiment.

The caller fingerprints all training inputs in experiment. Each step contains
the full adapter, not the optimizer or data. SHA-256 detects accidental damage,
not malicious replacement of both the payload and the manifest.
"""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

_ADAPTER = "adapter.safetensors"
_MANIFEST = "manifest.json"


def _name(step: int) -> str:
    return f"step-{step:08d}"


def _manifest(experiment: str, step: int, payload: bytes) -> bytes:
    info = {"experiment": experiment, "step": step,
            "sha256": hashlib.sha256(payload).hexdigest()}
    return (json.dumps(info, sort_keys=True) + "\n").encode("ascii")


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def latest(root: Path, experiment: str) -> tuple[int, bytes | None]:
    """Check the full sequence and return the last completed step, ignoring staging."""
    if not isinstance(experiment, str) or not experiment.strip():
        raise ValueError("Se requiere la huella del experimento.")
    if not root.exists() and not root.is_symlink():
        return 0, None
    step, data = 0, None
    try:
        entries = [p for p in root.iterdir() if not p.name.startswith(".pending-")]
        for step, folder in enumerate(sorted(entries, key=lambda p: (len(p.name), p.name)), 1):
            if folder.name != _name(step) or folder.is_symlink() or not folder.is_dir():
                raise ValueError(f"Se esperaba una versión válida en {_name(step)}.")
            adapter, manifest = folder / _ADAPTER, folder / _MANIFEST
            if any(p.is_symlink() or not p.is_file() for p in (adapter, manifest)):
                raise ValueError(f"Versión {step} incompleta.")
            data = adapter.read_bytes()
            if not data or manifest.read_bytes() != _manifest(experiment, step, data):
                raise ValueError(f"Versión {step} dañada o experimento incompatible.")
    except OSError as exc:
        raise ValueError("No se pudo leer el historial de adaptadores.") from exc
    return step, data


def commit(root: Path, experiment: str, step: int, payload: bytes) -> Path:
    """Publish a new immutable step by renaming a sibling directory on local disk."""
    if type(step) is not int or step < 1 or not isinstance(payload, bytes) or not payload:
        raise ValueError("Se requiere un paso positivo y un adaptador no vacío.")
    last, _ = latest(root, experiment)
    target = root / _name(step)
    if step <= last:
        if (target / _ADAPTER).read_bytes() != payload:
            raise ValueError(f"La versión {step} ya tiene otro contenido.")
        return target / _ADAPTER
    if step != last + 1:
        raise ValueError(f"El próximo paso debe ser {last + 1}.")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".pending-") as name:
        stage = Path(name)
        for filename, data in ((_ADAPTER, payload), (_MANIFEST, _manifest(experiment, step, payload))):
            with (stage / filename).open("xb") as out:
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
        _sync_dir(stage)
        stage.rename(target)
        _sync_dir(root)
    return target / _ADAPTER
