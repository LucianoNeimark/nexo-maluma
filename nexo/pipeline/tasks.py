"""Read one immutable snapshot of a v1 task, independently of the product app."""
import hashlib
import json
import os
import re
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from nexo.weights import ROOT

LABELS = ("envios", "pagos", "devoluciones", "cuenta")
FILES = ("train.jsonl", "eval.jsonl", "test.jsonl")


@dataclass(frozen=True)
class Task:
    task_id: str | None
    train: list[dict]
    eval: list[dict]
    test: list[dict]
    digest: str


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Clave JSON repetida.")
    return result


def _read(folder, name):
    def opener(path, flags):
        return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)

    with open(name, "rb", opener=opener) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Se requiere un archivo regular.")
        return stream.read()


def _rows(raw):
    rows = []
    for line in raw.splitlines():
        row = json.loads(line.decode("utf-8"), object_pairs_hook=_object)
        if (not isinstance(row, dict) or row.keys() != {"text", "label"}
                or row["label"] not in LABELS or not isinstance(row["text"], str)
                or not row["text"].strip() or len(row["text"]) > 300):
            raise ValueError("Ejemplo inválido.")
        row["text"].encode("utf-8")  # Reject unpaired surrogates before tokenization.
        rows.append(row)
    if not rows:
        raise ValueError("Partición vacía.")
    return rows


def load(runs: Path, task_id: str | None) -> Task:
    if task_id is not None and (not isinstance(task_id, str)
                                or not re.fullmatch("[0-9a-f]{32}", task_id)):
        raise ValueError("Identificador de tarea inválido.")

    custom = task_id is not None
    paths = (Path(runs) / "tasks", task_id) if custom else (ROOT / "data",)
    digest = hashlib.sha256((task_id or "nexo.mvp").encode())
    parts = [[], [], []]
    try:
        with ExitStack() as stack:
            # Pin the directory while reading all files, even across an atomic rename.
            folder = None
            for path in paths:
                folder = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
                stack.callback(os.close, folder)
            if custom:
                manifest = json.loads(_read(folder, "task.json").decode("utf-8"),
                                      object_pairs_hook=_object)
                if (not isinstance(manifest, dict) or manifest.get("schema") != "nexo.task.v1"
                        or manifest.get("task_id") != task_id
                        or manifest.get("kind") != "support_classification"
                        or manifest.get("labels") != list(LABELS)
                        or not isinstance(manifest.get("sha256"), dict)
                        or manifest["sha256"].keys() != set(FILES)):
                    raise ValueError("Manifiesto incompatible.")
            for i, name in enumerate(FILES if custom else FILES[:2]):
                raw = _read(folder, name)
                checksum = hashlib.sha256(raw)
                if custom and manifest["sha256"][name] != checksum.hexdigest():
                    raise ValueError("El archivo no coincide con su manifiesto.")
                digest.update(checksum.digest())
                parts[i] = _rows(raw)
    except (ValueError, OSError, RecursionError) as exc:
        raise ValueError("Tarea inválida o incompleta.") from exc
    return Task(task_id, *parts, digest.hexdigest())
