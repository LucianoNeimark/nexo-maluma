"""One tracker-assisted adapter transfer after training. No peers choose paths."""
import asyncio
import ipaddress
import os
import re
import secrets
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import numpy as np

from nexo.pipeline.runtime import require
from nexo.pipeline.transport import identity
from .swarm_pieces import PIECE_SIZE, fetch_piece, manifest

_EXTRA = {"share_init": {"manifest"}, "share_push": set(),
          "share_pull": {"sources"}, "share_finish": set()}
_TAILNET = ipaddress.IPv4Network("100.64.0.0/10")


def _endpoint(host, port):
    require(type(host) is str and type(port) is int and 1 <= port <= 65535)
    ip = ipaddress.IPv4Address(host)
    require(ip.is_loopback or ip in _TAILNET)
    return host, port


def _indices(values, count):
    require(type(values) is list and len(values) <= count)
    require(all(type(i) is int and 0 <= i < count for i in values))
    require(len(values) == len(set(values)))
    return set(values)


class PeerShare:
    """A worker accepts one tracker announcement and at most one bounded pull."""

    def __init__(self, store, port: int, token: str, folder: Path):
        require(type(port) is int and 0 <= port <= 65535)
        require(type(token) is str and re.fullmatch(r"[0-9a-f]{64}", token))
        self.store, self.port, self.token, self.folder = store, port, token, Path(folder)
        self.owner = None
        self.pulled = self.done = False

    def _push(self, arrays):
        require(0 < len(arrays) <= self.count)
        for key, value in arrays.items():
            require(type(key) is str and re.fullmatch(r"p(0|[1-9][0-9]{0,2})", key))
            i = int(key[1:])
            size = min(PIECE_SIZE, self.size - i * PIECE_SIZE)
            require(i < self.count and isinstance(value, np.ndarray)
                    and value.dtype == np.uint8 and value.shape == (size,))
            self.store.put(i, value.tobytes())

    def _pull(self, sources):
        require(not self.pulled and type(sources) is list and 1 <= len(sources) <= 8)
        taken = set(self.store.have())
        for src in sources:
            require(type(src) is dict and src.keys() == {"host", "port", "indices"})
            _endpoint(src["host"], src["port"])
            indices = _indices(src["indices"], self.count)
            require(indices and not (indices & taken))
            taken.update(indices)
        self.pulled = True
        # Leave time for route verification and the reply before the 20 s hub timeout.
        deadline = time.monotonic() + 4
        for src in sources:
            for i in src["indices"]:
                if time.monotonic() >= deadline:
                    return
                try:
                    data = fetch_piece(src["host"], src["port"], self.token, self.sha, i, timeout=2)
                    self.store.put(i, data)
                except (OSError, ValueError):
                    # Skip this source. The tracker fills every remaining gap.
                    break

    def _save(self):
        data = self.store.assemble()
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Only link a fully written, private file. Never replace an existing artifact.
        with tempfile.NamedTemporaryFile(dir=self.folder) as tmp:
            tmp.write(data)
            tmp.flush()
            os.link(tmp.name, self.folder / "adapter.safetensors")
        self.done = True

    def execute(self, meta, arrays):
        key = identity(meta)
        op = key["op"]
        require(not self.done and op in _EXTRA and meta.keys() == key.keys() | _EXTRA[op])
        require(key["stage"] == key["step"] == 0 and type(arrays) is dict)
        require(op == "share_push" or not arrays)
        owner = key["run"], key["attempt"]
        if op == "share_init":
            require(self.owner is None)
            spec = meta["manifest"]
            self.store.configure(spec)
            self.sha, self.size, self.count = spec["sha256"], spec["size"], len(spec["pieces"])
            self.owner = owner
        else:
            require(owner == self.owner)
            if op == "share_push":
                self._push(arrays)
            elif op == "share_pull":
                self._pull(meta["sources"])
            else:
                self._save()
        return dict(port=self.port, have=self.store.have(), sha256=self.sha, complete=self.done), {}


async def distribute(hub, data: bytes, progress=print) -> dict:
    """Stripe once, ask available peers to trade, then repair gaps from the host."""
    spec = manifest(data)
    count = len(spec["pieces"])
    names = sorted(hub.available())
    report = dict(piece_count=count, peer_pieces=0, host_pieces=0, complete=[], sha256=spec["sha256"])
    base = dict(run=secrets.token_hex(16), attempt=secrets.token_hex(16), step=0, stage=0)
    have, endpoints = {}, {}

    async def send(name, op, *, push=None, **fields):
        arrays = {}
        if push:
            for i in push:
                piece = memoryview(data)[i * PIECE_SIZE:(i + 1) * PIECE_SIZE]
                arrays[f"p{i}"] = np.frombuffer(piece, dtype=np.uint8)
        try:
            reply, tensors = await hub.call(name, dict(base, op=op, **fields), arrays, timeout=20)
            require(type(reply) is dict and not tensors and reply.get("sha256") == spec["sha256"])
            seen = _indices(reply.get("have"), count)
            old = have.get(name, set())
            require(old <= seen and reply.get("complete") is (op == "share_finish"))
            if op == "share_init":
                port, host = reply.get("port"), hub.address(name)
                require(type(port) is int and 0 <= port <= 65535)
                if port and host:
                    # A worker with no usable peer route still gets the host copy.
                    with suppress(ValueError):
                        endpoints[name] = _endpoint(host, port)
            elif op == "share_push":
                require(seen == old | set(push))
                report["host_pieces"] += len(push)
            elif op == "share_pull":
                report["peer_pieces"] += len(seen - old)
            elif len(seen) == count:
                report["complete"].append(name)
            have[name] = seen
        except (OSError, ValueError, KeyError, RuntimeError):
            have.pop(name, None)
            endpoints.pop(name, None)

    await asyncio.gather(*(send(n, "share_init", manifest=spec) for n in names))
    seeders = sorted(endpoints)
    # No seeder is necessary for a coordinator-only fallback.
    if seeders and len(have) > 1:
        stripes = {n: set(range(j, count, len(seeders))) - have[n] for j, n in enumerate(seeders)}
        await asyncio.gather(*(send(n, "share_push", push=ids) for n, ids in stripes.items() if ids))
        pulls = {}
        for name, present in have.items():
            needed = set(range(count)) - present
            sources = []
            for peer, (host, port) in endpoints.items():
                offered = needed & have[peer]
                if offered:
                    sources.append(dict(host=host, port=port, indices=sorted(offered)))
                    needed -= offered
            if sources:
                pulls[name] = sources
        await asyncio.gather(*(send(n, "share_pull", sources=src) for n, src in pulls.items()))

    gaps = {n: set(range(count)) - present for n, present in have.items()}
    await asyncio.gather(*(send(n, "share_push", push=ids) for n, ids in gaps.items() if ids))
    await asyncio.gather(*(send(n, "share_finish") for n in sorted(have)))
    report["complete"].sort()
    progress(f"Adapter verified on {len(report['complete'])}/{len(names)} workers · "
             f"{report['peer_pieces']} peer pieces · {report['host_pieces']} host pieces")
    return report
