"""Optional, read-only loopback status for the production Swarm page."""
import json
import re
import secrets
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ORIGIN = "https://nexo-rondas.vercel.app"
PORT = 18969
_WORKER = re.compile(r"N-[0-9a-f]{8}")


def _worker(name):
    return type(name) is str and _WORKER.fullmatch(name)


def _count(n, limit, default=0):
    return n if type(n) is int and 0 <= n <= limit else default


def _number(n):
    return float(n) if type(n) in (int, float) and 0 <= n <= 1e12 else None


def _ranges(report, events):
    # A new plan precedes the first commit with its new cuts.
    source = next((e for e in reversed(events) if e.get("event") == "plan"), report)
    names, cuts = source.get("stages"), source.get("cuts")
    if (not isinstance(names, list) or len(names) not in (2, 3) or names[1] != "B"
            or not all(n == "B" or _worker(n) for n in names) or len(set(names)) != len(names)
            or not isinstance(cuts, list) or len(cuts) != len(names) + 1
            or not all(type(i) is int for i in cuts) or cuts != sorted(set(cuts))
            or cuts[0] != 0 or cuts[-1] != 24):
        return {}
    return dict(zip(names, zip(cuts, cuts[1:])))


class _View:
    def __init__(self, port):
        self.enabled, self.port = False, port
        self._session, self._target = secrets.token_hex(8), 4
        self.update(None, {})

    def update(self, report, available, *, stopped=False, target=None):
        """Publish one immutable byte string. The HTTP thread never touches the engine."""
        report = report or {}
        self._target = _count(target or report.get("target_steps"), 20) or self._target
        steps = _count(report.get("steps"), self._target)
        events = report.get("events") or []
        last = events[-1].get("event") if events else None
        recoveries = sum(e.get("event") == "recovery" for e in events)
        spans = _ranges(report, events)
        status = "training" if spans or steps else "waiting"
        if last == "waiting":
            status = "recovering" if recoveries else "waiting"
        if last == "recovery":
            status = "recovering"
        if steps == self._target and last == "complete":
            status = "complete"
        if stopped:
            status = "stopped"

        counts = report.get("contributions") or {}
        names = set(spans) | {"B"} | {n for n in (*available, *counts) if _worker(n)}
        nodes = []
        for name in [*spans, *sorted(names - spans.keys())]:
            active = not stopped and (name == "B" or name in available)
            sample = available.get(name)
            metrics = sample[1] if isinstance(sample, tuple) and len(sample) == 2 else None
            start, end = spans.get(name, (None, None))
            nodes.append(dict(name=name, start=start, end=end, active=active,
                              rtt_ms=_number(metrics.get("rtt_ms")) if isinstance(metrics, dict) else None,
                              contributions=steps if name == "B" else _count(counts.get(name), steps)))
        losses = report.get("losses") or []
        distribution = report.get("distribution") or {}
        copies = distribution.get("complete")
        snapshot = dict(id=self._session, status=status, steps=steps, target=self._target, nodes=nodes,
                        loss=_number(losses[-1]) if losses else None, recoveries=recoveries,
                        replicas=len({n for n in copies if _worker(n)}) if isinstance(copies, list) else None,
                        peer_pieces=_count(distribution.get("peer_pieces"), 1024, None))
        self.body = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode()


class _Handler(BaseHTTPRequestHandler):
    timeout = 2

    def log_message(self, *args):
        pass

    def send_error(self, code, *args, **kwargs):
        # Never echo the path, headers or a request body into a response.
        self.send_response_only(code)
        self.send_header("Content-Length", "0")
        self.end_headers()
        self.close_connection = True

    def _serve(self):
        h = self.headers
        preflight = self.command == "OPTIONS"
        if (self.requestline != f"{self.command} /status {self.request_version}"
                or h.get_all("Host") != [f"127.0.0.1:{self.server.server_port}"]
                or h.get_all("Origin") != [ORIGIN]
                or h.get_all("Content-Length", ["0"]) != ["0"]
                or any(k in h for k in ("Authorization", "Cookie", "Transfer-Encoding", "Forwarded",
                                        "Proxy-Authorization", "Expect"))
                or any(k.lower().startswith("x-forwarded-") for k in h)):
            return self.send_error(403)
        if preflight:
            headers = h.get_all("Access-Control-Request-Headers", [])
            if (h.get_all("Access-Control-Request-Method") != ["GET"]
                    or [v.lower() for v in headers] != ["x-nexo-monitor"]
                    or h.get_all("Access-Control-Request-Private-Network", ["true"]) != ["true"]):
                return self.send_error(403)
        elif h.get_all("X-Nexo-Monitor") != ["1"]:
            return self.send_error(403)
        self.send_response_only(204 if preflight else 200)
        self.send_header("Access-Control-Allow-Origin", ORIGIN)
        self.send_header("Vary", "Origin")
        self.send_header("Cache-Control", "no-store")
        if preflight:
            self.send_header("Access-Control-Allow-Methods", "GET")
            self.send_header("Access-Control-Allow-Headers", "X-Nexo-Monitor")
            if "Access-Control-Request-Private-Network" in h:
                self.send_header("Access-Control-Allow-Private-Network", "true")
            self.end_headers()
        else:
            body = self.server.view.body
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    do_GET = do_OPTIONS = _serve


class _Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass  # Browser cancellations must not log addresses or interrupt training.


@contextmanager
def monitor(port=PORT):
    """Bind only to IPv4 loopback. Port zero requests an ephemeral test port."""
    if type(port) is not int or port not in (PORT, 0):
        raise ValueError("Unsupported monitor port")
    view = _View(port)
    try:
        server = _Server(("127.0.0.1", port), _Handler)
    except OSError:
        yield view
        return
    with server:
        server.view = view
        view.port = server.server_port
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        view.enabled = True
        try:
            yield view
        finally:
            view.enabled = False
            server.shutdown()
            thread.join()
