"""Bounded, pre-training measurements on the existing authenticated worker channel."""
import math
import re
import secrets
from statistics import median
from time import perf_counter

import numpy as np

from nexo.pipeline.transport import identity

# Approximately one 148-slot, width-896 FP32 activation. No peer-selected sizes.
_SIZE = 512 * 1024
_PAYLOAD = np.frombuffer(bytes(_SIZE), dtype=np.uint8)
_FIELDS = {"name", "first_capacity", "capacity", "forward_ms", "backward_ms",
           "coordinator", "peak_mib", "ram_mib", "protocol", "stage_limit"}


def _worker(name):
    return isinstance(name, str) and re.fullmatch(r"A|C|N-[0-9a-f]{8}", name) is not None


def _profile(data):
    # Keep host names, addresses, credentials and arbitrary metadata off this channel.
    if not isinstance(data, dict) or not data.keys() <= _FIELDS or not _worker(data.get("name")):
        raise ValueError("Invalid probe profile")
    for key, value in data.items():
        if key in ("name", "protocol"):
            valid = isinstance(value, str) and 0 < len(value) <= 64
        elif key == "coordinator":
            valid = value is False
        else:
            valid = type(value) in (int, float) and 0 <= value <= 1e12
        if not valid:
            raise ValueError("Invalid probe field")
    return dict(data)


def _check(arrays, expected):
    if not isinstance(arrays, dict) or arrays.keys() != ({"data"} if expected else set()):
        raise ValueError("Unexpected probe payload")
    if expected:
        data = arrays["data"]
        if not (isinstance(data, np.ndarray) and data.dtype == np.uint8 and data.shape == (_SIZE,)):
            raise ValueError("Invalid probe tensor")


class ProbeHandler:
    """Respond to fixed probes without loading or changing a stage."""

    def __init__(self, inner, profile):
        self.inner = inner
        self.profile = _profile(profile)

    def execute(self, meta, arrays):
        if meta.get("op") != "probe":
            return self.inner.execute(meta, arrays)
        direction = meta.get("direction")
        if direction not in ("ping", "up", "down") or meta.keys() != identity(meta).keys() | {"direction"}:
            raise ValueError("Invalid probe command")
        _check(arrays, direction == "down")
        return {"profile": self.profile}, {"data": _PAYLOAD} if direction == "up" else {}


async def measure(hub, name, samples=5):
    """Estimate application RTT and worker-relative rates before assigning layers.

    After a warm-up call each consecutive RPC includes a result ACK and next
    worker poll (~one RTT), then dispatch and reply (~another RTT). Halving
    empty cycles estimates a warm RPC RTT including application overhead.
    Subtract the median empty cycle from payload cycles only when their timings
    separate. Otherwise use the full payload cycle for conservative goodput.
    This is a short transfer test, not a sustained line-rate measurement.
    """
    if not _worker(name) or type(samples) is not int or not 1 <= samples <= 20:
        raise ValueError("Expected a Lab or Swarm worker and 1–20 samples")
    meta = dict(run=secrets.token_hex(16), attempt=secrets.token_hex(16),
                stage=0, step=0, op="probe")
    profile = None

    async def probe(direction):
        nonlocal profile
        arrays = {"data": _PAYLOAD} if direction == "down" else {}
        start = perf_counter()
        info, result = await hub.call(name, dict(meta, direction=direction), arrays, timeout=15)
        elapsed = perf_counter() - start
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid probe timing")
        _check(result, direction == "up")
        current = _profile(info.get("profile"))
        if current["name"] != name or (profile is not None and current != profile):
            raise ValueError("Worker profile changed during probe")
        profile = current
        return elapsed

    await probe("ping")  # First poll may already be waiting.
    times = {"ping": [], "up": [], "down": []}
    for _ in range(samples):
        for direction, observations in times.items():
            observations.append(await probe(direction))
    empty = times["ping"]

    def rate(payload):
        elapsed = median(payload)
        if min(payload) > max(empty):
            elapsed -= median(empty)
        return _SIZE * 8 / elapsed / 1e6

    return profile, dict(samples=samples, rtt_ms=median(empty) * 500,
                         p95_ms=sorted(empty)[math.ceil(.95 * samples) - 1] * 500,
                         up_mbps=rate(times["up"]), down_mbps=rate(times["down"]))
