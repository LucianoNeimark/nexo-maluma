"""One bounded, authenticated channel per stage, initiated by the worker."""
import asyncio
import hashlib
import hmac
import json
import math
import os
import re
import struct
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from starlette.requests import ClientDisconnect

from .profile import MAX_STAGES

MAX_FRAME = 32 * 1024**2
MAX_HEADER = 1024**2
MIME = "application/octet-stream"
NAME = re.compile(r"[a-zA-Z0-9_-]{1,36}")
_HEX = re.compile(r"[0-9a-f]{32}")
_TYPES = {"<f4", "<i4", "<u4", "<i8", "|u1"}
_MAGIC = b"NXP1"
FAST_WIRE = "compact-poll-v1"


def _require(condition):
    if not condition:
        raise ValueError("Trama de pipeline inválida.")


def _unique(items):
    result = dict(items)
    _require(len(items) == len(result))
    return result


def _size(name, dtype, shape):
    _require(isinstance(name, str) and 1 <= len(name) <= 256)
    _require(isinstance(dtype, str) and dtype in _TYPES)
    _require(isinstance(shape, (tuple, list)) and len(shape) <= 4)
    _require(all(type(n) is int and 0 < n <= MAX_FRAME for n in shape))
    size = math.prod(shape) * np.dtype(dtype).itemsize
    _require(size <= MAX_FRAME)
    return size


def _metadata(obj, depth=0):
    _require(depth < 20)
    if isinstance(obj, dict):
        for key, value in obj.items():
            _require(isinstance(key, str))
            _metadata(value, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _metadata(value, depth + 1)
    elif isinstance(obj, float):
        _require(math.isfinite(obj))
    else:
        _require(obj is None or isinstance(obj, (int, str)))


def pack(meta: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """NXP1, uint32 header length, JSON [metadata, descriptors], C-order bytes."""
    _require(isinstance(meta, dict) and isinstance(arrays, dict) and len(arrays) <= 512)
    _metadata(meta)
    descriptors, payload = [], []
    total = 8
    for name, a in arrays.items():
        _require(isinstance(a, np.ndarray))
        total += _size(name, a.dtype.str, a.shape)
        _require(total <= MAX_FRAME and np.isfinite(a).all())
        descriptors.append((name, a.dtype.str, a.shape))
        payload.append(a.tobytes())
    header = json.dumps([meta, descriptors], allow_nan=False, separators=(",", ":")).encode()
    _require(len(header) <= MAX_HEADER and total + len(header) <= MAX_FRAME)
    return b"".join([_MAGIC, struct.pack("!I", len(header)), header, *payload])


def unpack(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    _require(8 <= len(data) <= MAX_FRAME and data[:4] == _MAGIC)
    length, = struct.unpack_from("!I", data, 4)
    pos = 8 + length
    _require(length <= MAX_HEADER and pos <= len(data))
    try:
        header = json.loads(data[8:pos].decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError:
        raise ValueError("Cabecera inválida.") from None
    _require(isinstance(header, list) and len(header) == 2)
    meta, descriptors = header
    _require(isinstance(meta, dict) and isinstance(descriptors, list) and len(descriptors) <= 512)
    _metadata(meta)
    arrays = {}
    for descriptor in descriptors:
        _require(isinstance(descriptor, list) and len(descriptor) == 3)
        name, dtype, shape = descriptor
        end = pos + _size(name, dtype, shape)
        _require(name not in arrays and end <= len(data))
        a = np.frombuffer(memoryview(data)[pos:end], dtype=dtype).reshape(shape)
        _require(np.isfinite(a).all())
        arrays[name] = a
        pos = end
    _require(pos == len(data))
    return meta, arrays


# NXC1 wraps NXP1 with a uint16 count and a tag per tensor in descriptor
# order. Only the network channel negotiates it. Checkpoints always use NXP1.
_COMPACT_MAGIC = b"NXC1"
_RAW, _BF16, _FP16 = range(3)


def _encode(x):
    if x.ndim != 3 or x.dtype.str != "<f4":
        return _RAW, x
    _require(np.isfinite(x).all())
    bits = x.view("<u4")
    # MLX BF16 values widened to FP32 have zero low words. Check without
    # allocating a mask the size of the whole activation.
    if not (np.bitwise_or.reduce(bits, axis=None) & 0xffff):
        words = np.ascontiguousarray(x).view("<u2")[..., 1::2].copy()
        tag = _BF16
    else:
        with np.errstate(over="ignore", under="ignore"):
            words = x.astype("<f2", order="C")
            if not np.array_equal(words.astype("<f4").view("<u4"), bits):
                return _RAW, x
        tag = _FP16
    return tag, words.view(np.uint8).reshape(*x.shape, 2)


def pack_frame(meta, arrays, *, compact=False):
    if not compact:
        return pack(meta, arrays)
    _require(isinstance(arrays, dict) and len(arrays) <= 512)
    total = 8
    for x in arrays.values():
        _require(isinstance(x, np.ndarray) and x.size)
        total += x.nbytes
        _require(total <= MAX_FRAME)
    tags = bytearray()
    tensors = {}
    saved = 0
    for name, x in arrays.items():
        tag, encoded = _encode(x)
        tensors[name] = encoded
        tags.append(tag)
        saved += x.nbytes - encoded.nbytes
    if saved <= 6 + 3 * len(tags):
        return pack(meta, arrays)
    try:
        inner = pack(meta, tensors)
    except ValueError:
        # Two extra shape characters per compact tensor can tip the header
        # over its cap. Keep any valid baseline frame interoperable.
        return pack(meta, arrays)
    prefix = _COMPACT_MAGIC + struct.pack("!H", len(tags)) + tags
    # Include the wrapper and the (slightly larger) packed header in the
    # expanded size bound. Near the limit, use plain NXP1 if it fits.
    if len(prefix) + len(inner) + saved > MAX_FRAME:
        return pack(meta, arrays)
    return prefix + inner


def unpack_frame(data, *, compact=False):
    if not compact or data[:4] != _COMPACT_MAGIC:
        return unpack(data)
    _require(6 <= len(data) <= MAX_FRAME)
    count, = struct.unpack_from("!H", data, 4)
    _require(1 <= count <= 512 and len(data) >= 6 + count)
    tags = data[6:6 + count]
    _require(any(tags) and all(tag in (_RAW, _BF16, _FP16) for tag in tags))
    meta, arrays = unpack(data[6 + count:])
    _require(len(arrays) == count)
    # Validate the entire expanded frame before allocating any FP32 result.
    expanded = len(data)
    for tag, x in zip(tags, arrays.values()):
        if tag:
            _require(x.dtype == np.uint8 and x.ndim == 4 and x.shape[-1] == 2)
            expanded += x.nbytes
    _require(expanded <= MAX_FRAME)
    for tag, (name, x) in zip(tags, arrays.items()):
        if tag:
            words = x.view("<u2").reshape(x.shape[:-1])
            if tag == _BF16:
                y = np.left_shift(words, 16, dtype="<u4").view("<f4")
            else:
                with np.errstate(invalid="ignore"):  # Reject signaling NaNs below.
                    y = words.view("<f2").astype("<f4")
            _require(np.isfinite(y).all())
            arrays[name] = y
    return meta, arrays


@cache
def machine_id() -> str:
    """Same opaque ID across processes on one boot. Zero means unverified."""
    try:
        value = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"],
            stderr=subprocess.DEVNULL, timeout=2,
        ).strip()
        return hashlib.sha256(uuid.UUID(value.decode()).bytes).hexdigest()[:32]
    except (ValueError, OSError, subprocess.SubprocessError):
        return "0" * 32


def _hex(value):
    return isinstance(value, str) and _HEX.fullmatch(value)


def identity(meta: dict) -> dict:
    """The attempt spans a run. Each microbatch RPC also has a single-use ID."""
    _require(isinstance(meta, dict) and _hex(meta.get("run")) and _hex(meta.get("attempt")))
    _require(type(meta.get("stage")) is int and 0 <= meta["stage"] < MAX_STAGES)
    _require(type(meta.get("step")) is int and 0 <= meta["step"] < 2**31)
    _require(isinstance(meta.get("op"), str) and NAME.fullmatch(meta["op"]))
    return {key: meta[key] for key in ("run", "attempt", "step", "stage", "op")}


@dataclass
class _Job:
    key: dict
    payload: bytes
    deadline: float
    reply: asyncio.Future
    sent: bool = False


@dataclass
class _Peer:
    machine: str
    session: str
    seen: float
    pending: asyncio.Event = field(default_factory=asyncio.Event)
    job: _Job | None = None
    polling: bool = False
    fast: bool = False


class Hub:
    """One RPC in flight per peer. Both listeners run on the same event loop."""

    def __init__(self, token: str, *, fast=None):
        self._auth = f"Bearer {token}".encode("ascii") if token else None
        self.fast = os.getenv("NEXO_SPLIT_WIRE") != "legacy" if fast is None else fast
        self._peers: dict[str, _Peer] = {}
        self.transfer_bytes = 0
        self.app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
        self.app.post("/v1")(self._exchange)

    def session_id(self, name):
        """Check ownership without making session identifiers part of public state."""
        return self._peers[name].session if name in self.nodes() else None

    def nodes(self):
        now = time.monotonic()
        for name, peer in list(self._peers.items()):
            if not peer.job and now - peer.seen > 10:
                del self._peers[name]
        return {name: {"machine": p.machine, "last_seen": p.seen, "busy": p.job is not None}
                for name, p in self._peers.items()}

    async def call(self, node: str, meta: dict, arrays: dict, timeout=60):
        if node not in self.nodes() or self._peers[node].job:
            raise ConnectionError("Etapa no disponible.")
        peer = self._peers[node]
        key = {**identity(meta), "id": uuid.uuid4().hex}
        envelope = {"id": key["id"], "input": meta}
        if peer.fast:
            envelope["wire"] = FAST_WIRE
        payload = pack_frame(envelope, arrays, compact=peer.fast)
        future = asyncio.get_running_loop().create_future()
        peer.job = _Job(key, payload, time.monotonic() + timeout, future)
        peer.pending.set()
        try:
            return await asyncio.wait_for(future, timeout)
        finally:
            peer.pending.clear()
            peer.job = None
            if future.cancelled() and self._peers.get(node) is peer:
                del self._peers[node]

    async def _exchange(self, request: Request):
        auth = request.headers.getlist("authorization")
        if not self._auth or len(auth) != 1 or not hmac.compare_digest(
            auth[0].encode("latin-1"), self._auth
        ):
            raise HTTPException(401, "Clave rechazada.")
        if (request.headers.get("content-type") != MIME
                or request.headers.get("content-encoding", "identity") != "identity"):
            raise HTTPException(415)
        length = request.headers.get("content-length", "")
        if not re.fullmatch(r"[0-9]{1,9}", length) or int(length) > MAX_FRAME:
            raise HTTPException(413)
        data = bytearray()
        try:
            async with asyncio.timeout(15):
                async for chunk in request.stream():
                    if len(data) + len(chunk) > int(length):
                        raise HTTPException(413)
                    data.extend(chunk)
            _require(len(data) == int(length))
            meta, arrays = unpack_frame(data, compact=self.fast)
            if data[:4] == _COMPACT_MAGIC:
                name = meta.get("name")
                peer = self._peers.get(name) if isinstance(name, str) else None
                _require(meta.get("kind") == "result" and peer and peer.fast)
            self.transfer_bytes += len(data)
            del data
            return await self._route(meta, arrays)
        except (ClientDisconnect, TimeoutError):
            raise HTTPException(408) from None
        except ValueError:
            raise HTTPException(400, "Mensaje inválido.") from None

    async def _route(self, meta, arrays):
        name, machine, session = meta.get("name"), meta.get("machine"), meta.get("session")
        _require(isinstance(name, str) and NAME.fullmatch(name) and _hex(machine) and _hex(session))
        self.nodes()
        peer = self._peers.get(name)
        if peer and (machine != peer.machine or session != peer.session):
            raise HTTPException(409, "Nombre de nodo en uso.")
        kind = meta.get("kind")
        if kind == "poll":
            _require(not arrays)
            if peer is None:
                if len(self._peers) >= 8:
                    raise HTTPException(409, "Límite de nodos.")
                fast = self.fast and meta.get("wire") == FAST_WIRE
                peer = self._peers[name] = _Peer(machine, session, time.monotonic(), fast=fast)
            return await self._poll(peer)
        if not peer:
            raise HTTPException(409, "Sesión vencida.")
        job = peer.job
        if kind == "leave":
            del self._peers[name]
            if job and not job.reply.done():
                job.reply.set_exception(ConnectionError("Nodo desconectado."))
            peer.pending.set()
            return Response(status_code=204)
        _require(kind in ("result", "error"))
        key = meta.get("key")
        identity(key)  # reject bool and floating point aliases before equality
        if (not job or not job.sent or job.reply.done() or time.monotonic() >= job.deadline
                or key != job.key):
            raise HTTPException(409, "Resultado vencido o duplicado.")
        peer.seen = time.monotonic()
        if kind == "result":
            _require(isinstance(meta.get("output"), dict))
            # With both peers upgraded, the result request doubles as the next
            # long poll. Clear the old signal *before* waking the caller, so it
            # cannot be mistaken for a new job. Probes still measure two RTTs.
            again = (peer.fast and meta.get("wire") == FAST_WIRE
                     and key["op"] not in ("probe", "finish", "close"))
            if again:
                peer.pending.clear()
            job.reply.set_result((meta["output"], arrays))
            if again:
                return await self._poll(peer)
        else:
            job.reply.set_exception(ConnectionError("La etapa rechazó la operación."))
        return Response(status_code=204)

    async def _poll(self, peer):
        if peer.polling or (peer.job and peer.job.sent and not peer.job.reply.done()):
            raise HTTPException(409, "Etapa ocupada.")
        peer.seen = time.monotonic()
        peer.polling = True
        try:
            async with asyncio.timeout(2):
                await peer.pending.wait()
        except TimeoutError:
            return Response(status_code=204)
        finally:
            peer.polling = False
        job = peer.job
        if not job or job.sent or job.reply.done() or time.monotonic() >= job.deadline:
            return Response(status_code=204)
        job.sent = True
        self.transfer_bytes += len(job.payload)
        return Response(content=job.payload, media_type=MIME)
