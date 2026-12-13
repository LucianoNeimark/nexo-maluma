"""Storage, offline handoff and fencing, with separate directories for each Mac."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from nexo.checkpoints import Checkpoints, leadership, main


class Engine:
    initial = np.zeros(3, dtype="<f4")

    def save(self, weights, path):
        path.write_bytes(weights.tobytes())

    def load(self, path):
        return np.fromfile(path, dtype="<f4")


def save(store, round_no=1):
    return store.save(np.full(3, round_no, dtype="<f4"), {
        "run": "a" * 32, "task_id": None, "round": round_no, "rounds": 8,
        "partitions": 3, "elapsed": 1.2, "history": [{"round": round_no}],
    })


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for field in ("REGISTRY", "REPLICA_DIR", "REPLICA_KEY", "STANDBY"):
        monkeypatch.delenv("NEXO_" + field, raising=False)


@pytest.fixture
def key(tmp_path):
    pytest.importorskip("cryptography")
    path = tmp_path / "private"
    path.write_bytes(os.urandom(32))
    path.chmod(0o600)
    return path


def test_immutable_save_corruption_falls_back_to_last_complete(tmp_path):
    store = Checkpoints(tmp_path, Engine())
    assert store.latest() is None and not list(tmp_path.iterdir())
    prior = save(store)
    newest = save(store, 2)
    assert store.load(newest["id"])[0] == newest
    folder = next(store.folder.glob("*-" + newest["id"]))
    (folder / "adapter.safetensors").write_bytes(b"\x00" * 12)
    (store.folder / "unfinished").mkdir()
    assert store.latest()[0] == prior
    np.testing.assert_equal(store.latest()[1], [1, 1, 1])
    with pytest.raises(ValueError):
        store.load(newest["id"])
    with pytest.raises(ValueError):
        store.load("../secret")
    bad = save(store, 3)
    path = next(store.folder.glob("*-" + bad["id"])) / "manifest.json"
    path.write_text(path.read_text().replace('"round":3', '"round":7'))
    assert store.latest()[0] == prior


def test_failed_save_never_publishes(tmp_path, monkeypatch):
    store = Checkpoints(tmp_path, Engine())
    prior = save(store)
    with pytest.raises(ValueError):
        store.save(np.zeros(3, dtype="<f4"), {"bad": "metadata"})
    with pytest.raises(ValueError):
        store.save(np.zeros(3, dtype="<f4"), {**prior, "loss": float("nan")})
    with pytest.raises(ValueError):
        store.save(np.full(3, np.inf, dtype="<f4"), prior)

    def crash(*args):
        raise OSError("power failure")

    monkeypatch.setattr(os, "rename", crash)
    with pytest.raises(OSError):
        save(store, 3)
    assert store.latest()[0] == prior


def test_leadership_exclusive_generation_fenced_after_exit(tmp_path):
    runs = tmp_path / "runs"
    with leadership(runs, Engine()) as first:
        store = Checkpoints(runs, Engine(), leader=first)
        saved = save(store)
        with pytest.raises(RuntimeError):
            with leadership(runs, Engine()):
                pytest.fail("Second leader started")
    with leadership(runs, Engine()) as second:
        assert second.generation > first.generation
        with pytest.raises(RuntimeError):
            save(store, 2)
        assert store.latest()[0] == saved
        record = json.loads(second.registry.read_bytes())
        second.registry.write_text(json.dumps({**record, "generation": second.generation + 1}))
        with pytest.raises(RuntimeError):
            second.assert_current()


def test_authenticated_transfer_and_rollback_protection(tmp_path, key):
    origin = Checkpoints(tmp_path / "A", Engine())
    dest = Checkpoints(tmp_path / "B", Engine())
    first, second = save(origin), save(origin, 2)
    older, current = tmp_path / "round-1.nexo", tmp_path / "round-2.nexo"
    assert origin.export_file(older, key, first["id"]) == first["id"]
    assert origin.export_file(current, key) == second["id"]
    assert b"partitions" not in current.read_bytes()
    with pytest.raises(FileExistsError):
        origin.export_file(current, key)
    assert dest.import_file(current, key) == second
    assert dest.import_file(current, key) == second
    assert len(list(dest.folder.iterdir())) == 1
    np.testing.assert_equal(dest.latest()[1], [2, 2, 2])
    with pytest.raises(ValueError):
        dest.import_file(older, key)
    wrong = tmp_path / "wrong"
    wrong.write_bytes(os.urandom(32))
    wrong.chmod(0o600)
    with pytest.raises(ValueError):
        dest.import_file(current, wrong)
    current.write_bytes(current.read_bytes()[:-1])
    with pytest.raises(ValueError):
        dest.import_file(current, key)
    assert dest.latest()[0] == second


def test_bad_key_permissions_and_symlinks_rejected(tmp_path, key):
    store = Checkpoints(tmp_path / "A", Engine())
    save(store)
    key.chmod(0o644)
    with pytest.raises(ValueError):
        store.export_file(tmp_path / "archive", key)
    key.chmod(0o600)
    path = next(store.folder.glob("*/adapter.safetensors"))
    path.unlink()
    path.symlink_to(key)
    with pytest.raises((OSError, ValueError)):
        store.export_file(tmp_path / "archive", key)
    assert not (tmp_path / "archive").exists()


def test_cli_offline_handoff_without_mlx(tmp_path, key, monkeypatch):
    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["nexo.checkpoints", *map(str, args)])
        main()

    generated = tmp_path / "new-key"
    cli("keygen", "--key", generated)
    assert generated.stat().st_mode & 0o777 == 0o600
    original = save(Checkpoints(tmp_path / "A", Engine()))
    archive = tmp_path / "transfer.nexo"
    cli("export", "--runs", tmp_path / "A", "--key", generated, "--file", archive)
    cli("import", "--runs", tmp_path / "B", "--key", generated, "--file", archive)
    assert Checkpoints(tmp_path / "B", Engine()).latest()[0] == original


@pytest.fixture
def shared(tmp_path, key, monkeypatch):
    registry, copies = tmp_path / "cluster", tmp_path / "copies"
    registry.mkdir()
    copies.mkdir()
    monkeypatch.setenv("NEXO_REGISTRY", str(registry))
    monkeypatch.setenv("NEXO_REPLICA_KEY", str(key))
    monkeypatch.setenv("NEXO_REPLICA_DIR", str(copies))
    return copies


def test_shared_single_writer_and_corrupt_replica_fallback(tmp_path, shared):
    primary, other = tmp_path / "A", tmp_path / "B"
    with leadership(primary, Engine()) as leader:
        store = Checkpoints(primary, Engine(), leader=leader)
        first = save(store)
        second = save(store, 2)
        with pytest.raises(RuntimeError):
            with leadership(other, Engine()):
                pytest.fail("Two machines became leader")
    (shared / (second["id"] + ".nexo")).write_bytes(b"partial")
    with leadership(other, Engine()) as takeover:
        assert takeover.generation == 2
        assert Checkpoints(other, Engine()).latest()[0] == first
    (shared / (first["id"] + ".nexo")).write_bytes(b"corruption")
    with pytest.raises(ValueError):
        with leadership(other, Engine()):
            pytest.fail("Started without valid replica")


def test_automatic_standby_after_abrupt_process_exit(tmp_path, shared):
    # Separate interpreter processes avoid inheriting descriptors across fork.
    primary, standby = tmp_path / "primary", tmp_path / "standby"
    ready, result = tmp_path / "ready", tmp_path / "result"
    script = """
import sys
import time
from pathlib import Path
import numpy as np
from nexo.checkpoints import leadership, Checkpoints
class Engine:
    initial = np.zeros(3, dtype='<f4')
    def save(self, weights, path):
        path.write_bytes(weights.tobytes())
    def load(self, path):
        return np.fromfile(path, dtype='<f4')
root, output = map(Path, sys.argv[1:])
engine = Engine()
with leadership(root, engine) as leader:
    store = Checkpoints(root, engine, leader=leader)
    if leader.generation == 1:
        meta = store.save(engine.initial, {'run': 'a'*32, 'round': 3, 'rounds': 8})
        output.write_text(meta['id'])
        time.sleep(45)
    else:
        output.write_text(str(leader.generation) + '-' + store.latest()[0]['id'])
"""

    def launch(folder, output, wait):
        return subprocess.Popen([sys.executable, "-c", script, str(folder), str(output)],
                                cwd=Path(__file__).resolve().parents[1],
                                env={**os.environ, "NEXO_STANDBY": str(int(wait))})

    def wait_until(path, process):
        deadline = time.monotonic() + 15
        while not path.exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.025)

    procs = [launch(primary, ready, False)]
    try:
        wait_until(ready, procs[0])
        procs.append(launch(standby, result, True))
        wait_until(standby / ".nexo.lock", procs[1])
        assert not result.exists()
        procs[0].kill()
        procs[0].wait(timeout=10)
        assert procs[1].wait(timeout=15) == 0
        assert result.read_text() == "2-" + ready.read_text()
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
