"""Single-run, memory-only adapter exchange over loopback or a verified tailnet."""
import hashlib
import hmac
import http.client
import ipaddress
import re
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PIECE_SIZE = 64 * 1024
MAX_SIZE = 8 * 1024 * 1024
_HASH = re.compile(r"[0-9a-f]{64}")
_PATH = re.compile(r"/pieces/([0-9a-f]{64})/(0|[1-9][0-9]{0,2})")
_TAILNET = ipaddress.IPv4Network("100.64.0.0/10")
_MIME = "application/octet-stream"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(data: bytes) -> dict:
    if type(data) is not bytes or not 0 < len(data) <= MAX_SIZE:
        raise ValueError("Expected 1 byte to 8 MiB of adapter data")
    return dict(sha256=_digest(data), size=len(data),
                pieces=[_digest(data[i:i + PIECE_SIZE]) for i in range(0, len(data), PIECE_SIZE)])


def _index(index, count):
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("Invalid piece index")


class PieceStore:
    """Pin one tracker manifest. A peer may serve verified pieces while downloading."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pinned = None
        self._data = {}

    def configure(self, manifest):
        if not isinstance(manifest, dict) or manifest.keys() != {"sha256", "size", "pieces"}:
            raise ValueError("Invalid adapter manifest")
        digest, size, pieces = manifest["sha256"], manifest["size"], manifest["pieces"]
        if (type(size) is not int or not 0 < size <= MAX_SIZE or type(pieces) is not list
                or len(pieces) != (size + PIECE_SIZE - 1) // PIECE_SIZE):
            raise ValueError("Invalid adapter dimensions")
        pinned = digest, size, tuple(pieces)
        if not all(type(h) is str and _HASH.fullmatch(h) for h in (digest, *pinned[2])):
            raise ValueError("Invalid adapter hashes")
        with self._lock:
            if self._pinned is not None and pinned != self._pinned:
                raise ValueError("Cannot switch artifacts during a session")
            self._pinned = pinned

    def put(self, index, data):
        with self._lock:
            if self._pinned is None:
                raise ValueError("Set the tracker manifest first")
            _, size, pieces = self._pinned
            _index(index, len(pieces))
            expected = min(PIECE_SIZE, size - index * PIECE_SIZE)
            if type(data) is not bytes or len(data) != expected or _digest(data) != pieces[index]:
                raise ValueError("Adapter piece failed verification")
            self._data[index] = data

    def get(self, index, *, sha256=None):
        with self._lock:
            if not self._pinned or (sha256 is not None and sha256 != self._pinned[0]):
                raise KeyError("Unknown adapter")
            _index(index, len(self._pinned[2]))
            return self._data[index]

    def have(self):
        with self._lock:
            return sorted(self._data)

    def assemble(self):
        with self._lock:
            if not self._pinned or len(self._data) != len(self._pinned[2]):
                raise ValueError("Incomplete adapter")
            data = b"".join(self._data[i] for i in range(len(self._data)))
            if _digest(data) != self._pinned[0]:
                raise ValueError("Adapter digest mismatch")
            return data


def _address(host, *, bind=False):
    if type(host) is not str:
        raise ValueError("Expected a literal IPv4 address")
    ip = ipaddress.IPv4Address(host)
    if ip.is_loopback:
        return ip
    if ip not in _TAILNET:
        raise ValueError("Expected loopback or Tailscale")
    # 100.64/10 can also be routed by an ISP. Require the active VPN and
    # (for a download) an online peer reached through its tunnel interface.
    from examples.product.lab import tailnet_host
    try:
        if tailnet_host(None if bind else host) != host:
            raise ConnectionError("Unexpected Tailscale address")
    except (RuntimeError, ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        raise ConnectionError("Cannot verify Tailscale route") from exc
    return ip


def _auth(token):
    if type(token) is not str or not re.fullmatch(r"[!-~]{24,256}", token):
        raise ValueError("Expected a temporary piece credential")
    return "Bearer " + token


class _Seeder(ThreadingHTTPServer):
    """Limit simultaneous sockets even when a peer abandons a request."""

    def __init__(self, ip, store, auth):
        self.store = store
        self.auth = auth.encode("ascii")
        self.loopback = ip.is_loopback
        self.slots = threading.BoundedSemaphore(8)
        super().__init__((str(ip), 0), _Handler)

    def verify_request(self, request, client_address):
        ip = ipaddress.IPv4Address(client_address[0])
        return ip.is_loopback if self.loopback else ip in _TAILNET

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class _Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def do_GET(self):
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not hmac.compare_digest(auth[0].encode("latin-1"), self.server.auth):
            self.send_error(401)
            return
        match = _PATH.fullmatch(self.path)
        if (not match or self.requestline != f"GET {self.path} {self.request_version}"
                or "Transfer-Encoding" in self.headers or "Content-Length" in self.headers):
            self.send_error(404)
            return
        try:
            piece = self.server.store.get(int(match[2]), sha256=match[1])
        except (KeyError, ValueError):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", _MIME)
        self.send_header("Content-Length", str(len(piece)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(piece)


@contextmanager
def seeder(store, host, token):
    """Advertise the ephemeral port only to the authenticated tracker."""
    auth = _auth(token)
    with _Seeder(_address(host, bind=True), store, auth) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def fetch_piece(host, port, token, sha256, index, timeout=4):
    """Fetch a bounded body directly, without proxies or redirects. Verify via put()."""
    _index(index, MAX_SIZE // PIECE_SIZE)
    if (type(port) is not int or not 1 <= port <= 65535 or type(sha256) is not str
            or not _HASH.fullmatch(sha256) or type(timeout) not in (int, float) or not 0 < timeout <= 30):
        raise ValueError("Invalid peer request")
    auth = _auth(token)
    ip = _address(host)
    conn = http.client.HTTPConnection(str(ip), port, timeout=timeout)
    try:
        conn.request("GET", f"/pieces/{sha256}/{index}", headers={"Authorization": auth})
        with conn.getresponse() as response:
            headers = response.headers
            lengths = headers.get_all("Content-Length", [])
            if (response.status != 200 or headers.get_all("Content-Type") != [_MIME]
                    or "Transfer-Encoding" in headers or "Content-Encoding" in headers
                    or len(lengths) != 1 or not re.fullmatch(r"[1-9][0-9]{0,4}", lengths[0])
                    or int(lengths[0]) > PIECE_SIZE):
                raise ConnectionError("Peer did not return a valid piece")
            return response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise ConnectionError("Peer transfer failed") from exc
    finally:
        conn.close()
