"""Reversible routing for the bundled example. Never load an imported repository."""

import asyncio
import difflib
import hashlib
import inspect
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from examples.product.sample import support, with_nexo
from examples.product.sample.mock_provider import MockOpenAI

from .datasets import LABELS

API = {"fedavg": "/api", "pipeline": "/api/pipeline"}
TIMEOUT_S = 1.5

# Apply the very same function that the runtime imports statically.
_ORIGINAL = Path(support.__file__).read_text(encoding="utf-8")
_CANDIDATE = _ORIGINAL.replace(inspect.getsource(support.classify),
                               inspect.getsource(with_nexo.classify), 1)


@dataclass(frozen=True)
class Decision:
    label: str | None = None
    confidence: float | None = None
    reason: str | None = None


def valid_score(value) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def validate(data, run: str, threshold: float) -> Decision:
    if not isinstance(data, dict) or data.get("route") not in ("local", "fallback"):
        return Decision(reason="invalid_response")
    if data["route"] == "fallback" and data.get("reason") == "no_adapter":
        return Decision(reason="no_adapter")
    if data.get("run") != run:
        return Decision(reason="run_mismatch")
    score = data.get("confidence")
    if not valid_score(score):
        return Decision(reason="invalid_response")
    if data["route"] == "fallback":
        reason = "low_confidence" if score < threshold else "provider_requested"
        return Decision(confidence=score, reason=reason)
    if data.get("label") not in LABELS:
        return Decision(reason="invalid_response")
    if score < threshold:
        return Decision(confidence=score, reason="low_confidence")
    return Decision(data["label"], score)


async def ask(client: httpx.AsyncClient, engine: str, run: str, text: str, threshold: float,
              selector: dict | None = None) -> Decision:
    try:
        async with asyncio.timeout(TIMEOUT_S):
            response = await client.post(API[engine] + "/classify",
                                         json={"text": text, "threshold": threshold, **(selector or {})})
            if response.status_code == 409:
                return Decision(reason="run_mismatch")
            response.raise_for_status()
            return validate(response.json(), run, threshold)
    except (TimeoutError, httpx.TimeoutException):
        return Decision(reason="timeout")
    except (httpx.HTTPError, OSError):
        return Decision(reason="unavailable")
    except (ValueError, RecursionError):
        return Decision(reason="invalid_response")


def bucket(text: str) -> int:
    """Stable gradual rollout without logging identifiers or message bodies."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") % 100


def _write(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        f.write(content)
    Path(f.name).replace(path)


class Trial:
    """One disposable example, pinned to one version of one classifier."""

    def __init__(self, runs: Path, engine: str, run: str, threshold: float, selector=None):
        self.engine, self.run, self.threshold = engine, run, threshold
        self.selector = dict(selector or {})
        self.mode, self.percent = "off", 0
        self.version = 0
        self.folder = Path(tempfile.mkdtemp(prefix="product-", dir=runs))
        self.path = self.folder / "support.py"
        if _CANDIDATE == _ORIGINAL:
            raise ValueError("La plantilla del ejemplo no coincide.")
        self.classify = with_nexo.classify
        self.diff = "".join(difflib.unified_diff(
            _ORIGINAL.splitlines(True), _CANDIDATE.splitlines(True),
            fromfile="a/examples/product/sample/support.py",
            tofile="b/examples/product/sample/support.py",
        ))
        _write(self.folder / "replacement.diff", self.diff)
        self.switch("off", 0)

    def switch(self, mode: str, percent: int) -> None:
        _write(self.path, _ORIGINAL if mode == "off" else _CANDIDATE)
        self.mode, self.percent = mode, percent
        self.version += 1

    async def resolve(self, client: httpx.AsyncClient, text: str) -> dict:
        start = time.perf_counter()
        mode, percent = self.mode, self.percent
        version = self.version
        selected = mode == "shadow" or (mode == "active" and bucket(text) < percent)
        decision = Decision(reason="outside_rollout" if mode == "active" else None)

        async def local(message):
            nonlocal decision
            decision = await ask(client, self.engine, self.run, message, self.threshold, self.selector)
            if self.version != version:
                decision = Decision(reason="rollout_changed")
            return decision.label if mode == "active" else None

        provider = MockOpenAI(nexo=local)
        fn = self.classify if selected else support.classify
        result = await fn(text, provider)
        if mode == "shadow":
            route = "shadow"
        elif not selected:
            route = "original"
        else:
            route = "fallback" if provider.telemetry else "local"
        return dict(**result, route=route, reason=decision.reason, confidence=decision.confidence,
                    shadow_label=decision.label if mode == "shadow" else None,
                    mode=mode, percent=percent, run=self.run, engine=self.engine,
                    latency_ms=(time.perf_counter() - start) * 1000, telemetry=provider.telemetry)
