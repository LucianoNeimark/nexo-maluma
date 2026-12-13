"""Immutable FedAvg round snapshots and an optional authenticated standby.

All owners of a failover group must use the SAME trusted registry with coherent
POSIX flock and atomic rename semantics. Never point the registry at synced
copies. This module does not distribute the corpus or any session credentials.
"""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile

import numpy as np

from .weights import ROOT

_ID = re.compile(r"[0-9a-f]{32}")
_ENTRY = re.compile(r"[0-9]{20}-([0-9a-f]{32})")
_MAX_META = 16 * 1024**2
_MAX_WEIGHTS = 64 * 1024**2
_MAGIC = b"NEXO-ROUND-1\0"


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _read(path, limit, *, private=False):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ValueError("Se esperaba un archivo sin enlaces.") from None
        raise
    with ExitStack() as stack:
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("Archivo inválido o demasiado grande.")
        if private and (info.st_mode & 0o077 or info.st_uid != os.getuid() or info.st_nlink != 1):
            raise ValueError("La clave debe pertenecer a tu usuario y tener permisos privados.")
        stream = stack.enter_context(os.fdopen(fd, "rb", closefd=False))
        data = stream.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("El archivo cambió durante la lectura.")
        return data


def _flush_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, data, *, replace=False):
    """Durable atomic publication. Never truncate a user's file on export."""
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
        _flush_dir(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


@dataclass(frozen=True)
class _Snapshot:
    manifest: bytes
    adapter: bytes

    @property
    def id(self):
        return hashlib.sha256(self.manifest).hexdigest()[:32]

    def verify(self):
        if not 0 < len(self.manifest) <= _MAX_META or not 0 < len(self.adapter) <= _MAX_WEIGHTS:
            raise ValueError("Tamaño de checkpoint inválido.")
        try:
            record = json.loads(self.manifest)
            meta = record["meta"]
            if (record["schema"] == "nexo.checkpoint.v1"
                    and record["sha256"] == hashlib.sha256(self.adapter).hexdigest()
                    and _ID.fullmatch(meta["run"])
                    and (meta.get("task_id") is None or _ID.fullmatch(meta["task_id"]))
                    and type(meta["round"]) is int and type(meta["rounds"]) is int
                    and 0 <= meta["round"] <= meta["rounds"] <= 12 and meta["rounds"] > 0
                    and self.manifest == _json(record)):
                return dict(meta, id=self.id)
        except (KeyError, TypeError, ValueError, RecursionError):
            pass
        raise ValueError("Manifiesto o adaptador inválido.")

    def seal(self, key):
        nonce = secrets.token_bytes(12)
        payload = len(self.manifest).to_bytes(4, "big") + self.manifest + self.adapter
        return _MAGIC + nonce + _cipher(key).encrypt(nonce, payload, _MAGIC)

    @classmethod
    def unseal(cls, path, key):
        cipher = _cipher(key)
        from cryptography.exceptions import InvalidTag

        blob = _read(path, _MAX_META + _MAX_WEIGHTS + 128)
        start = len(_MAGIC)
        if not blob.startswith(_MAGIC) or len(blob) < start + 12 + 16 + 4:
            raise ValueError("Formato de réplica inválido.")
        try:
            payload = cipher.decrypt(blob[start:start + 12], blob[start + 12:], _MAGIC)
        except InvalidTag:
            raise ValueError("Clave incorrecta o réplica alterada.") from None
        end = 4 + int.from_bytes(payload[:4], "big")
        snapshot = cls(payload[4:end], payload[end:])
        snapshot.verify()
        return snapshot


def _external_key(key):
    path = key.resolve()
    if path.is_relative_to(ROOT.resolve()) or any((p / ".git").exists() for p in path.parents):
        raise ValueError("La clave de réplica debe quedar fuera del repositorio.")


def _cipher(key):
    try:
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    except ImportError:
        raise RuntimeError("Instalá requirements-coordinator.txt para transferir checkpoints.") from None
    _external_key(key)
    raw = _read(key, 32, private=True)
    if len(raw) != 32:
        raise ValueError("Clave de réplica inválida.")
    return ChaCha20Poly1305(raw)


class Checkpoints:
    def __init__(self, root, engine, *, leader=None):
        self.folder = Path(root) / "checkpoints"
        self.engine = engine
        self.leader = leader

    def _entries(self):
        if self.folder.is_symlink():
            raise ValueError("El almacén de checkpoints no puede ser un enlace.")
        if not self.folder.exists():
            return []
        return sorted((p for p in self.folder.iterdir() if _ENTRY.fullmatch(p.name)), reverse=True)

    def _snapshot(self, entry):
        if entry.is_symlink():
            raise ValueError("Directorio de checkpoint inválido.")
        snapshot = _Snapshot(_read(entry / "manifest.json", _MAX_META),
                             _read(entry / "adapter.safetensors", _MAX_WEIGHTS))
        if not entry.name.endswith("-" + snapshot.id):
            raise ValueError("El identificador del checkpoint no coincide.")
        return snapshot

    def _decode(self, snapshot):
        meta = snapshot.verify()
        if self.engine is None:  # Offline transfer. Validate the model at server startup.
            return meta, None
        # Feed the engine the exact bytes whose digest was verified.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            path.write_bytes(snapshot.adapter)
            try:
                weights = self.engine.load(path)
            except Exception as exc:
                raise ValueError("Adaptador incompatible o dañado.") from exc
        if weights.shape != self.engine.initial.shape or not np.isfinite(weights).all():
            raise ValueError("El adaptador no coincide con el modelo.")
        return meta, weights

    def _find(self, checkpoint_id=None):
        if checkpoint_id is not None and not _ID.fullmatch(checkpoint_id):
            raise ValueError("Identificador de checkpoint inválido.")
        for entry in self._entries():
            if checkpoint_id is not None and not entry.name.endswith("-" + checkpoint_id):
                continue
            try:
                snapshot = self._snapshot(entry)
                return snapshot, self._decode(snapshot)
            except (ValueError, FileNotFoundError):
                continue
        if checkpoint_id is not None:
            raise ValueError("No hay un checkpoint válido con ese identificador.")
        return None, None

    def latest(self):
        return self._find()[1]

    def load(self, checkpoint_id):
        if not isinstance(checkpoint_id, str):
            raise ValueError("Identificador de checkpoint inválido.")
        return self._find(checkpoint_id)[1]

    def _publish(self, snapshot, *, replicate=False):
        meta, _ = self._decode(snapshot)
        if not self.folder.exists():
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            _flush_dir(self.folder.parent)
        entries = self._entries()
        serial = int(entries[0].name[:20]) + 1 if entries else 1
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            stage = Path(tmp)
            _write(stage / "adapter.safetensors", snapshot.adapter)
            _write(stage / "manifest.json", snapshot.manifest)
            if self.leader is not None:
                if replicate:
                    self.leader.replicate(snapshot)
                self.leader.assert_current()
            os.rename(stage, self.folder / f"{serial:020d}-{snapshot.id}")
            _flush_dir(self.folder)
        return meta

    def save(self, weights, meta):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            self.engine.save(weights, path)
            adapter = _read(path, _MAX_WEIGHTS)
        record = {"schema": "nexo.checkpoint.v1", "nonce": secrets.token_hex(16),
                  "sha256": hashlib.sha256(adapter).hexdigest(), "meta": meta}
        return self._publish(_Snapshot(_json(record), adapter), replicate=True)

    def export_file(self, path, key, checkpoint_id=None):
        snapshot, _ = self._find(checkpoint_id)
        if snapshot is None:
            raise ValueError("No hay ningún checkpoint verificado para exportar.")
        _write(Path(path), snapshot.seal(Path(key)))
        return snapshot.id

    def import_file(self, path, key):
        snapshot = _Snapshot.unseal(Path(path), Path(key))
        current = self.latest()
        if current:
            meta = snapshot.verify()
            if current[0]["id"] == snapshot.id:
                return current[0]
            if current[0]["run"] == meta["run"] and current[0]["round"] >= meta["round"]:
                raise ValueError("La réplica es anterior o entra en conflicto con la ronda local.")
        return self._publish(snapshot, replicate=True)


@dataclass
class Leader:
    locks: list
    registry: Path
    generation: int
    replica: Path | None
    key: Path | None
    checkpoints: list

    def assert_current(self):
        """Fail closed if a mount disappears, lock is replaced or leader changes."""
        for path, lock in self.locks:
            if (lock.closed or not os.path.samestat(os.fstat(lock.fileno()), path.lstat())):
                raise RuntimeError("Se perdió el bloqueo de la coordinadora.")
        record = json.loads(_read(self.registry, 2048))
        if record["generation"] != self.generation:
            raise RuntimeError("La generación de coordinación dejó de ser válida.")

    def _commit(self, ids):
        state = {"generation": self.generation, "checkpoints": ids}
        _write(self.registry, _json(state), replace=True)
        self.checkpoints = ids

    def replicate(self, snapshot):
        if self.replica is None:
            return
        self.assert_current()
        destination = self.replica / (snapshot.id + ".nexo")
        _write(destination, snapshot.seal(self.key), replace=True)
        if _Snapshot.unseal(destination, self.key) != snapshot:
            raise ValueError("La réplica no coincide con el checkpoint.")
        self.assert_current()
        self._commit([snapshot.id] + self.checkpoints[:1])

    def restore(self, store):
        for checkpoint_id in self.checkpoints:
            try:
                snapshot = _Snapshot.unseal(self.replica / (checkpoint_id + ".nexo"), self.key)
                if snapshot.id != checkpoint_id:
                    continue
                current = store.latest()
                if not current or current[0]["id"] != checkpoint_id:
                    store._publish(snapshot)
            except (ValueError, FileNotFoundError):
                continue
            if checkpoint_id != self.checkpoints[0]:
                self._commit([checkpoint_id])
            return
        if self.checkpoints:
            raise ValueError("No se pudo recuperar una réplica válida. Verificá archivos y clave.")


@contextmanager
def leadership(runs, engine):
    """Own the local store and optionally a shared, pre-mounted POSIX registry."""
    runs = Path(runs)
    runs.mkdir(mode=0o700, parents=True, exist_ok=True)
    registry = Path(os.environ.get("NEXO_REGISTRY") or runs)
    standby = os.environ.get("NEXO_STANDBY") == "1"
    path, keyfile = os.environ.get("NEXO_REPLICA_DIR"), os.environ.get("NEXO_REPLICA_KEY")
    shared = registry.resolve() != runs.resolve()
    if bool(path) != bool(keyfile) or (shared and not path):
        raise ValueError("Configurá NEXO_REPLICA_DIR y NEXO_REPLICA_KEY juntos para el relevo.")
    replica = Path(path) if path else None
    key = Path(keyfile) if keyfile else None
    if replica:
        if not replica.is_dir() or not registry.is_dir() or replica.is_symlink() or registry.is_symlink():
            raise ValueError("Montá los directorios de registro y réplica antes de iniciar.")
        _cipher(key)
    with ExitStack() as stack:
        locks = []
        for folder in ([runs, registry] if shared else [runs]):
            lock_path = folder / ".nexo.lock"
            descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            lock = stack.enter_context(os.fdopen(descriptor, "r+b"))
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if standby else fcntl.LOCK_NB))
            except BlockingIOError:
                raise RuntimeError("Ya hay una coordinadora activa para este registro.") from None
            locks.append((lock_path, lock))

        record_file = registry / ".nexo-leader.json"
        try:
            record = json.loads(_read(record_file, 2048))
            generation, ids = record["generation"], record["checkpoints"]
            if (type(generation) is not int or generation < 1 or not isinstance(ids, list)
                    or len(ids) > 2 or any(not _ID.fullmatch(value) for value in ids)):
                raise ValueError("Registro de coordinación inválido.")
        except FileNotFoundError:
            generation, ids = 0, []
        if ids and replica is None:
            raise ValueError("Este registro requiere su ubicación y clave de réplica.")
        leader = Leader(locks, record_file, generation + 1, replica, key, ids)
        leader._commit(ids)
        leader.assert_current()
        if shared:
            leader.restore(Checkpoints(runs, engine, leader=leader))
        yield leader


def main():
    parser = argparse.ArgumentParser(description="Trasladar checkpoints FedAvg sin claves de sesión.")
    commands = parser.add_subparsers(dest="command", required=True)
    for operation in ("keygen", "export", "import"):
        sub = commands.add_parser(operation)
        sub.add_argument("--key", type=Path, required=True)
        if operation != "keygen":
            sub.add_argument("--runs", type=Path, required=True)
            sub.add_argument("--file", type=Path, required=True)
        if operation == "export":
            sub.add_argument("--id", type=str)
    args = parser.parse_args()
    try:
        if args.command == "keygen":
            _external_key(args.key)
            _write(args.key, secrets.token_bytes(32))
            print("Clave creada. Guardala separada del archivo cifrado.")
        elif args.command == "export":
            exported = Checkpoints(args.runs, None).export_file(args.file, args.key, args.id)
            print(f"Checkpoint exportado {exported}")
        else:
            with leadership(args.runs, None) as leader:
                store = Checkpoints(args.runs, None, leader=leader)
                restored = store.import_file(args.file, args.key)
                print(f"Checkpoint importado {restored['id']}. Se validará el modelo al iniciar.")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
