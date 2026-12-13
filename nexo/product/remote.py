"""Dashboard operations for one owner-approved, private session.

The caller authenticates the browser and protects the transport. This boundary
only speaks to the configured loopback coordinator. No browser URL, credentials,
headers or redirects participate in the local request.
"""
import json
import re

import httpx

_JSON = "application/json"
_GET = {"/api/state", "/api/adapter", "/api/pipeline/state",
        "/api/product/evaluation", "/api/product/distribution", "/red/api/state"}
_POST = {
    "/api/start", "/api/stop", "/api/resume", "/api/predict",
    "/api/pipeline/start", "/api/pipeline/stop", "/api/pipeline/resume",
    "/api/product/scan", "/api/product/estimate", "/api/product/tasks/demo",
    "/api/product/plan", "/api/product/play", "/api/product/forecast",
    "/api/product/verify-pipeline", "/api/product/uploads",
    "/api/product/evaluate", "/api/product/replacement", "/api/product/resolve",
    "/red/api/start", "/red/api/stop", "/red/api/predict",
}
_BATCH = re.compile(r"/api/product/uploads/[0-9a-f]{32}/(?:batch|finish)")
_FILE = re.compile(r"/red/api/runs/[0-9a-f]{32}/(?:adapter|patch|report)")
_SECRET = {"authorization", "proxy-authorization", "cookie", "set-cookie", "token",
           "access_token", "refresh_token", "password", "api_key", "secret", "vpn_token"}
_PRIVATE = {"vpn_url", "location", "device_id", "lat", "lon", "latitude", "longitude",
            "coordinates", "ip", "address", "username", "hostname"}
_CHIP = re.compile(r"Apple M[0-9]{1,2}(?: Pro| Max| Ultra)?")
_WORKER = {"local", "enabled", "status", "samples", "seconds", "loss"}


def _error(status, message):
    return status, _JSON, json.dumps({"detail": message}).encode()


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs) or any(k.lower() in _SECRET for k in result):
        raise ValueError
    return result


def _payload(body):
    data = json.loads(body.decode("utf-8"), object_pairs_hook=_object)
    if not isinstance(data, dict):
        raise ValueError
    # Reject non-finite numbers and isolated Unicode surrogates. Forward the
    # original bytes so a batch at the panel's byte limit remains valid.
    json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return data


class Gateway:
    def __init__(self, client: httpx.AsyncClient):
        base = client.base_url
        if (base.scheme != "http" or base.host not in {"127.0.0.1", "::1"}
                or base.userinfo or base.raw_path != b"/" or base.fragment):
            raise ValueError("The dashboard requires a fixed loopback endpoint.")
        self.client = client
        self.base = base
        self.aliases = {}

    def _alias(self, key):
        return self.aliases.setdefault(key, f"Node {len(self.aliases) + 1:02d}")

    def _clean(self, value):
        if isinstance(value, list):
            return [self._clean(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for field, item in value.items():
            if field.lower() in _SECRET:
                continue
            if field.lower() in _PRIVATE:
                result[field] = None
            elif field == "workers" and isinstance(item, list):
                result[field] = [self._worker(row) for row in item]
            elif field == "node" and item in ("A", "B", "C") and value.keys() == {"node", "from", "to"}:
                # Fixed Lab role labels must match the two endpoints of each link.
                result[field] = item
            elif field in {"node", "worker"} and isinstance(item, str):
                # Pipeline stages and FedAvg contribution logs refer to worker IDs.
                result[field] = self._alias(item)
            elif field in {"nodes", "accounts"} and isinstance(item, list):
                rows = self._clean(item)
                for index, row in enumerate(rows, 1):
                    account = row.get("account", row.get("id"))
                    if "name" in row:
                        row["name"] = "Project" if account == "project" else (
                            f"Node {account[-1]}" if account in ("node1", "node2", "node3")
                            else f"Node {index}")
                result[field] = rows
            else:
                result[field] = self._clean(item)
        return result

    def _worker(self, worker):
        alias = self._alias(worker["id"])
        chip = worker.get("chip")
        row = {k: v for k, v in worker.items() if k in _WORKER}
        row.update(id=alias, name=alias, location=None, device_id=None,
                   chip=chip if isinstance(chip, str) and _CHIP.fullmatch(chip) else None)
        return row

    async def request(self, method: str, path: str, body: bytes = b"") -> tuple[int, str, bytes]:
        if not isinstance(path, str) or not isinstance(body, bytes):
            return _error(400, "Invalid request.")
        if path in _GET or _FILE.fullmatch(path):
            expected = "GET"
        elif path in _POST or _BATCH.fullmatch(path):
            expected = "POST"
        else:
            return _error(403, "This operation is unavailable remotely.")
        if method != expected:
            return _error(405, "Method not allowed.")
        if len(body) > 8192:
            return _error(413, "Split the request into batches of at most 8,192 bytes.")
        headers = {"X-Nexo": "1"}
        if method == "POST":
            try:
                data = _payload(body)
            except (ValueError, RecursionError):
                return _error(400, "Expected a UTF-8 JSON object.")
            if path == "/api/product/scan" and data.get("kind") != "sample":
                return _error(403, "Only the sample repository can be scanned remotely.")
            headers["Content-Type"] = _JSON
        elif body:
            return _error(400, "GET requests must have an empty body.")

        # Construct independently of the HTTP client's default headers, cookie
        # jar and query parameters. The local API remains responsible for schemas.
        request = httpx.Request(method, self.base.copy_with(path=path), headers=headers, content=body)
        try:
            reply = await self.client.send(request, auth=None, follow_redirects=False)
        except httpx.TimeoutException:
            return _error(504, "The coordinator timed out. Check its status before retrying.")
        except (httpx.HTTPError, OSError):
            return _error(502, "Could not reach the coordinator.")
        status = reply.status_code
        if not 200 <= status < 300:
            if 400 <= status < 600:
                return _error(status, "The coordinator rejected the request. Check the local panel.")
            return _error(502, "Unexpected coordinator response.")

        mime = reply.headers.get("content-type", "").partition(";")[0].strip().lower()
        if path == "/api/adapter" or path.endswith("/adapter"):
            if mime == "application/octet-stream":
                return status, mime, reply.content
        elif path.endswith("/patch"):
            if mime == "text/plain":
                return status, "text/plain; charset=utf-8", reply.content
        elif mime == _JSON:
            try:
                data = self._clean(json.loads(reply.content.decode("utf-8")))
                if isinstance(data, dict) or (path == "/api/product/evaluation" and data is None):
                    return status, _JSON, json.dumps(data, ensure_ascii=False, allow_nan=False,
                                                     separators=(",", ":")).encode()
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                pass
        return _error(502, "Unexpected coordinator response.")
