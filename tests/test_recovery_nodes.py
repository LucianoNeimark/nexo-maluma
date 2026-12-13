"""Revocable, installation-scoped credentials and in-flight job renewal."""
import base64
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from nexo import worker


def test_legacy_does_not_touch_disk_and_can_be_limited_to_local(tmp_path, monkeypatch):
    monkeypatch.delenv("NEXO_REQUIRE_NODE_KEYS", raising=False)
    registry = worker.NodeCredentials(tmp_path, "demo")
    assert registry.authenticate("Bearer demo") == "legacy"
    for wrong in ("", "demo", "Bearer ", "Bearer démo", "Bearer demo\n",
                  "Bearer nexo_bad", f"Bearer nexo_{'a'*32}.{'b'*43}"):
        assert registry.authenticate(wrong) is None
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv("NEXO_REQUIRE_NODE_KEYS", "1")
    strict = worker.NodeCredentials(tmp_path, "demo")
    assert strict.authenticate("Bearer demo") is None
    assert strict.authenticate("Bearer demo", vpn=False) == "legacy"
    assert worker.NodeCredentials(tmp_path, "").authenticate("Bearer ") is None
    monkeypatch.setenv("NEXO_REQUIRE_NODE_KEYS", "typo")
    with pytest.raises(ValueError):
        worker.NodeCredentials(tmp_path, "demo")


def test_independent_installations_rotate_and_revoke_live(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXO_REQUIRE_NODE_KEYS", "1")
    root = tmp_path / "runs"
    server = worker.NodeCredentials(root, "session")
    issuer = worker.NodeCredentials(root, "")
    a, b = tmp_path / "a", tmp_path / "b"
    first, second = issuer.issue(a), issuer.issue(b)
    assert first != second and re.fullmatch("[0-9a-f]{32}", first)
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in (a, b))
    key_a, key_b = a.read_text().strip(), b.read_text().strip()
    assert key_a != key_b and (issuer.directory / first).read_bytes() != key_a.encode()
    assert all(len(p.read_bytes()) == 32 for p in issuer.directory.iterdir())
    assert server.authenticate("Bearer " + key_a) == first
    assert server.authenticate("Bearer " + key_b) == second
    assert server.authenticate("Bearer " + key_a.replace(first, second)) is None
    assert worker.NodeCredentials(root, "new-session").authenticate("Bearer " + key_a) == first
    issuer.revoke(first)
    assert server.authenticate("Bearer " + key_a) is None
    assert server.authenticate("Bearer " + key_b) == second
    assert worker.NodeCredentials(tmp_path / "another", "").authenticate("Bearer " + key_b) is None


def test_reject_overwrite_corruption_and_unsafe_paths(tmp_path):
    registry = worker.NodeCredentials(tmp_path / "runs", "")
    output = tmp_path / "key"
    identity = registry.issue(output)
    initial = output.read_text()
    with pytest.raises(FileExistsError):
        registry.issue(output)
    with pytest.raises(ValueError):
        registry.issue(registry.directory / "export")
    with pytest.raises(ValueError):
        registry.revoke("../../key")
    assert output.read_text() == initial
    record = registry.directory / identity
    assert list(registry.directory.iterdir()) == [record]
    backup = tmp_path / "verifier"
    record.rename(backup)
    record.symlink_to(backup)
    assert registry.authenticate("Bearer " + initial.strip()) is None
    record.unlink()
    record.write_bytes(backup.read_bytes() + b"x")
    record.chmod(0o600)
    assert registry.authenticate("Bearer " + initial.strip()) is None
    record.write_bytes(backup.read_bytes())
    record.chmod(0o644)
    assert registry.authenticate("Bearer " + initial.strip()) is None


def test_cli_output_never_echoes_key(tmp_path):
    root = tmp_path / "runs"
    output = tmp_path / "new handoff.txt"

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "nexo.worker", "credentials", *args],
            env={**os.environ, "NEXO_RUNS": str(root)}, check=True,
            cwd=Path(worker.__file__).resolve().parents[1], capture_output=True, text=True,
        )

    issue = cli("issue", "--output", output)
    key = output.read_text().strip()
    assert key and key not in issue.stdout + issue.stderr
    server = worker.NodeCredentials(root, "")
    identity = server.authenticate("Bearer " + key)
    assert identity in issue.stdout
    revoke = cli("revoke", identity)
    assert key not in revoke.stdout + revoke.stderr
    assert server.authenticate("Bearer " + key) is None


@pytest.mark.parametrize("reply", [204, 404, 409])
def test_heartbeat_renews_busy_lease_without_changing_payload(monkeypatch, reply):
    monkeypatch.setattr(worker, "HEARTBEAT_SECONDS", 0.01)
    seen = []
    ready = threading.Event()
    node_id = "a" * 32
    lease = {"id": node_id, "run": "b" * 32, "round": 4}
    payload = json.dumps({
        "run": lease["run"], "round": 4, "adapter": base64.b64encode(bytes(4)).decode(),
        "rows": [{"text": "Pago duplicado", "label": "pagos"}],
    }).encode()

    class SlowModel:
        initial = np.zeros(1, dtype="<f4")

        def train(self, weights, rows, round_no):
            assert ready.wait(3)
            if reply != 204:
                time.sleep(0.05)
            return weights + 1, 0.5

    def handle(request):
        seen.append((request.url.path, request.headers.get("Authorization"), json.loads(request.content)))
        if len(seen) == 1:
            raise httpx.ReadTimeout("transient error")
        if reply != 204 or len(seen) >= 3:
            ready.set()
        return httpx.Response(reply)

    with httpx.Client(base_url="http://127.0.0.1", headers={"Authorization": "Bearer user"},
                      transport=httpx.MockTransport(handle)) as client:
        result = worker.train(SlowModel(), payload, node_id, client=client)
    assert {k: result[k] for k in lease} == lease
    assert seen == [("/worker/heartbeat", "Bearer user", lease)] * len(seen)
    assert (len(seen) >= 3 if reply == 204 else len(seen) == 2)
    assert not any(t.name == "nexo-heartbeat" for t in threading.enumerate())


def test_training_failure_stops_heartbeat(monkeypatch):
    monkeypatch.setattr(worker, "HEARTBEAT_SECONDS", 0.01)
    with pytest.raises(RuntimeError), worker._heartbeat(object(), {}, None):
        raise RuntimeError("local MLX error")
    assert not any(t.name == "nexo-heartbeat" for t in threading.enumerate())
