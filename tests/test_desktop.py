"""Exercise the JSON protocol with isolated Python and no GPU dependency."""
import base64
import io
import json
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from nexo import desktop, worker


KEY = "secret-for-desktop-protocol-test"
CONFIG = {"name": "Mac-0185E2", "ip": "100.100.7.8", "token": KEY}


def settings(**overrides):
    return (json.dumps(CONFIG | overrides) + "\n").encode()


@pytest.mark.parametrize("ip,expected", [
    ("100.65.0.2", "http://100.65.0.2:8766"),
    (" 192.168.1.9:8999 ", "http://192.168.1.9:8999"),
    ("127.0.0.1", "http://127.0.0.1:8766"),
])
def test_private_endpoint(ip, expected):
    assert desktop.read_settings(io.BytesIO(settings(ip=ip))) == (expected, KEY, CONFIG["name"])


@pytest.mark.parametrize("payload", [
    b"{invalid}\n", b"[]\n", b"{}", b'{"token": null}\n', settings(ip="vpn.example.org"),
    settings(ip="8.8.8.8"), settings(ip="100.90.2.1/path"), settings(ip="10.0.0.1:65536"),
    settings(ip="10.0.0.1:0"), settings(ip="10.0.0.1:"), settings(ip="100.90.0.1@example.org"),
    settings(ip=None), settings(token=""), settings(token="x\n" + KEY),
    settings(token=KEY * 512), settings(name="x" * 37),
])
def test_reject_invalid_protocol_without_echoing_inputs(payload):
    with pytest.raises(worker.WorkerError) as exc:
        desktop.read_settings(io.BytesIO(payload))
    assert KEY not in str(exc.value)


@pytest.fixture
def packaged_worker(tmp_path):
    # Include spaces in the app path, just like installation in /Applications.
    package = tmp_path / "Nexo Nodo.app" / "Contents" / "Resources" / "project" / "nexo"
    package.mkdir(parents=True)
    project = Path(desktop.__file__).parent
    for filename in ["__init__.py", "desktop.py", "worker.py", "node_location.py", "region.py"]:
        shutil.copyfile(project / filename, package / filename)
    (package / "weights.py").write_text('REVISION = "test"\ndef ready(): return True\n')
    (package / "model.py").write_text(
        "import numpy as np\n"
        "class Model:\n"
        "    initial = np.zeros(4, dtype=np.float32)\n"
        "    def train(self, flat, rows, round_no):\n"
        "        return flat + 2, 0.41\n")
    with subprocess.Popen(
        [sys.executable, "-I", "-B", str(package / "desktop.py")],
        cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, bufsize=0,
    ) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            logs = proc.stdout.read() + proc.stderr.read()
            assert KEY.encode() not in logs


@pytest.fixture
def endpoint():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.server.hints.append((self.headers.get("X-Nexo-Timezone"), self.headers.get("X-Nexo-Area")))
            self.server.requests.append((self.path, self.headers["Authorization"], data))
            status, body = self.server.replies.pop(0) if self.server.replies else (204, None)
            self.send_response(status)
            self.end_headers()
            if body is not None:
                self.wfile.write(json.dumps(body).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.replies, server.requests, server.hints = [], [], []
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=2)


def event(proc, expected):
    assert select.select([proc.stdout], [], [], 10)[0], f"Falta evento {expected}"
    line = proc.stdout.readline()
    assert KEY.encode() not in line
    packet = json.loads(line)
    assert set(packet) == {"event", "message"}
    assert packet["event"] == expected
    return packet["message"]


def test_bad_key_never_signals_ready(packaged_worker, endpoint):
    proc = packaged_worker
    endpoint.replies = [(401, {"detail": KEY})]
    proc.stdin.write(settings(ip=f"127.0.0.1:{endpoint.server_port}"))
    event(proc, "loading")
    event(proc, "connecting")
    assert "clave" in event(proc, "error").lower()
    assert proc.wait(timeout=5) == 1
    assert not proc.stdout.read()


def test_reconnect_train_and_shutdown_on_eof(packaged_worker, endpoint):
    proc = packaged_worker
    job = {"run": "1" * 32, "round": 3, "adapter": base64.b64encode(bytes(16)).decode(),
           "rows": [{"text": "¿Cuándo llega?", "label": "envios"}] * 53}
    endpoint.replies = [(503, None), (204, None), (200, job), (200, {"ok": True})]
    proc.stdin.write(settings(ip=f"127.0.0.1:{endpoint.server_port}"))
    event(proc, "loading")
    event(proc, "connecting")
    event(proc, "retry")
    event(proc, "ready")
    message = event(proc, "training")
    assert "Ronda 3" in message and "53 ejemplos" in message
    assert "Ronda 3" in event(proc, "sent")
    assert all(req[1] == "Bearer " + KEY for req in endpoint.requests)
    path, _, body = endpoint.requests[3]
    assert path == "/worker/result" and body["loss"] == 0.41
    assert endpoint.requests[0][2]["name"] == CONFIG["name"]
    assert body["id"] == endpoint.requests[0][2]["id"]
    proc.stdin.close()
    proc.wait(timeout=3)

@pytest.mark.parametrize("share", [True, False])
def test_native_location_is_optional_and_can_arrive_after_the_first_poll(packaged_worker, endpoint, share):
    import time

    proc = packaged_worker
    hint = {"zone": "Asia/Tokyo"} if share else {}
    proc.stdin.write(settings(ip=f"127.0.0.1:{endpoint.server_port}", **hint))
    event(proc, "loading")
    event(proc, "connecting")
    event(proc, "ready")
    assert endpoint.hints[0] == ("Asia/Tokyo" if share else None, None)
    # Split the optional JSON across two writes as a real pipe may do.
    proc.stdin.write(b'{"area":"35.7,')
    proc.stdin.write(b'139.7"}\n')
    deadline = time.monotonic() + 6
    while len(endpoint.hints) < 3 and time.monotonic() < deadline:
        time.sleep(.025)
    assert len(endpoint.hints) >= 3
    assert endpoint.hints[-1] == (None, "35.7,139.7" if share else None)
    assert all("zone" not in payload and "area" not in payload for _, _, payload in endpoint.requests)
