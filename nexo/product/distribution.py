"""Read only finished Nexo Lab reports. Do not start probes or load MLX."""
from contextlib import ExitStack
from heapq import nlargest
from itertools import islice
import json
import os
from pathlib import Path
import re
import stat

_SESSION = re.compile(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}")
_MAX_ENTRIES = 2048
_MAX_SESSIONS = 24
_MAX_BYTES = 128 * 1024
_DIR = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY


def _positive(value):
    return type(value) in (int, float) and 0 < value <= 1e12


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _measurement(data, timestamp):
    # Both loopback and physical runs measure actual traffic. Only loopback
    # permits injected latency, recorded separately even when the delay is zero.
    delay = data["synthetic_rtt_c_ms"]
    mode, steps = data["connected"], data["steps"]
    links, ranking = data["links"], data["ranking"]
    if (type(delay) not in (int, float) or delay != 0
            or mode not in ("local_processes", "physical_macs")
            or type(steps) is not int or not 1 <= steps <= 20
            or not isinstance(links, dict) or set(links) not in ({"A"}, {"A", "C"})):
        return None
    measured = []
    for name, link in sorted(links.items()):
        if (type(link["samples"]) is not int or not 1 <= link["samples"] <= 20
                or not all(_positive(link[k]) for k in ("rtt_ms", "p95_ms", "up_mbps", "down_mbps"))
                or link["p95_ms"] < link["rtt_ms"]):
            return None
        measured.append({"from": name, "to": "B", "rtt_ms": float(link["rtt_ms"])})

    transport, candidates = ranking["transport"], ranking["candidates"]
    selected = ranking["selected"]
    names, cuts = selected["stages"], selected["cuts"]
    if (transport not in ("standard", "bundled") or type(candidates) is not int
            or not 1 <= candidates <= (553 if len(links) == 2 else 24)
            or not isinstance(names, list) or not 1 <= len(names) <= 3
            or len(set(names)) != len(names) or not set(names) <= links.keys() | {"B"}
            or (ranking.get("policy") == "all" and len(names) != len(links) + 1)
            or names[len(names) // 2] != "B" or (len(names) == 1 and transport == "bundled")
            or not isinstance(cuts, list) or len(cuts) != len(names) + 1
            or cuts[0] != 0 or cuts[-1] != 24 or any(type(x) is not int for x in cuts)
            or any(a >= b for a, b in zip(cuts, cuts[1:]))):
        return None

    training = data["training"]
    if training is not None and (
            training["verified"] is not True or training["transport"] != transport
            or training["mode"] != (mode if len(names) > 1 else "local_processes")
            or type(training["steps"]) is not int or training["steps"] != steps
            or training["stages"] != names or training["cuts"] != cuts
            or any(type(n) is not int for n in training["cuts"])):
        return None

    # Only the comparison with the single-machine reference counts here.
    # A benchmark of two transports on the same layout is a separate check.
    comparison = training.get("parity") if training else None
    if comparison is not None and (not isinstance(comparison, dict) or type(comparison["exact"]) is not bool):
        return None
    parity = comparison["exact"] if comparison is not None else None

    # Return an explicit projection. Profiles, IDs, checkpoint keys, filenames
    # and arbitrary extra report metadata never enter the browser response.
    stages = [{"node": n, "from": a, "to": b - 1} for n, a, b in zip(names, cuts, cuts[1:])]
    return dict(local=mode == "local_processes", measured_at=timestamp, steps=steps,
                transport=transport, links=measured, stages=stages, trained=training is not None,
                candidates=candidates, parity=parity)


def _read(stream, info):
    raw = stream.read(_MAX_BYTES + 1)
    if len(raw) != info.st_size or os.fstat(stream.fileno()).st_mtime_ns != info.st_mtime_ns:
        return None
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
        return _measurement(data, info.st_mtime)
    except (ValueError, KeyError, TypeError, RecursionError):
        return None


class Reports:
    """Keep only bounded, redacted results for unchanged regular files."""

    def __init__(self, *run_roots):
        self.folders = {Path(root).absolute() / "wan-lab" for root in run_roots}
        self._cache = {}

    def _scan(self, folder, results):
        cached = self._cache
        with ExitStack() as stack:
            fd = None
            for part in folder.parts:
                fd = os.open(part, _DIR, dir_fd=fd)
                stack.callback(os.close, fd)
            with os.scandir(fd) as entries:
                names = (e.name for e in islice(entries, _MAX_ENTRIES) if _SESSION.fullmatch(e.name))
                recent = nlargest(_MAX_SESSIONS, names)
            for name in recent:
                try:
                    session = os.open(name, _DIR, dir_fd=fd)
                    try:
                        file = os.open("report.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                       dir_fd=session)
                    finally:
                        os.close(session)
                    with os.fdopen(file, "rb") as stream:
                        info = os.fstat(file)
                        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                                or not 0 < info.st_size <= _MAX_BYTES or info.st_mtime_ns <= 0):
                            continue
                        key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                        results[key] = cached[key] if key in cached else _read(stream, info)
                except OSError:
                    continue

    def latest(self):
        results = {}
        for folder in self.folders:
            try:
                self._scan(folder, results)
            except OSError:
                continue
        self._cache = results
        return max((m for m in results.values() if m), key=lambda m: m["measured_at"], default=None)
