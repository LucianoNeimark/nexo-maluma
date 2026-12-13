"""Authenticated, dynamically measured membership for a single Swarm run."""
import asyncio
import ipaddress
import re
import secrets
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic

from fastapi import HTTPException, Request

from nexo.pipeline.profile import MAX_STAGES
from nexo.pipeline.transport import Hub, machine_id
from .wan_probe import measure

_ORIGIN = ContextVar("swarm_origin", default=None)
_NAME = re.compile(r"N-[0-9a-f]{8}")
_TAILNET = ipaddress.IPv4Network("100.64.0.0/10")
_ZERO = "0" * 32


@dataclass
class _Member:
    peer: object
    address: str
    sample: tuple | None = None
    probe: asyncio.Task | None = None
    interrupted: bool = False
    measured_at: float = 0.


class SwarmHub(Hub):
    """Only verified samples can enter the scheduler. Keep transport identities private."""

    def __init__(self, token, *, demo=False, after_forward=None):
        super().__init__(token)
        self.demo = demo
        self.after_forward = after_forward if demo else None
        self._host = machine_id()
        self._frozen = False
        self._members = {}
        self._retired = deque(maxlen=32)
        self._probes = set()

    async def _exchange(self, request: Request):
        origin = _ORIGIN.set(request.client.host if request.client else None)
        try:
            return await super()._exchange(request)
        finally:
            _ORIGIN.reset(origin)

    async def _route(self, meta, arrays):
        # Hub has authenticated and decoded the request. Ignore all address claims.
        name, addr = meta.get("name"), _ORIGIN.get()
        if not isinstance(name, str) or not _NAME.fullmatch(name) or not addr:
            raise HTTPException(403, "Invalid Swarm participant")
        ip = ipaddress.IPv4Address(addr)
        if not (ip.is_loopback if self.demo else ip in _TAILNET):
            raise HTTPException(403, "Wrong network for this session")
        self.nodes()
        member = self._members.get(name)
        if member and member.address != addr:
            raise HTTPException(409, "Participant address changed")
        if meta.get("kind") == "poll" and member is None:
            if self._frozen or (name, meta.get("session")) in self._retired:
                raise HTTPException(409, "Session closed")
            machine = meta.get("machine")
            if not self.demo and (self._host == _ZERO or machine in (_ZERO, self._host)
                                  or any(p.machine == machine for p in self._peers.values())):
                raise HTTPException(409, "A distinct physical Mac is required")
        response = await super()._route(meta, arrays)
        if meta.get("kind") == "leave" and member:
            self._retire(name, member)
        return response

    async def _poll(self, peer):
        # Hub creates each new peer immediately before its first long poll.
        name = next(n for n, p in self._peers.items() if p is peer)
        if name not in self._members:
            member = self._members[name] = _Member(peer, _ORIGIN.get())
            member.probe = asyncio.create_task(self._calibrate(name, member))
            self._probes.add(member.probe)
            member.probe.add_done_callback(self._probes.discard)
        result = await super()._poll(peer)
        if self._peers.get(name) is not peer:
            raise HTTPException(409, "Session closed")
        return result

    async def _calibrate(self, name, member, samples=3):
        try:
            profile, metrics = await measure(self, name, samples=samples)
            # Legacy kits support the head and tail but not remote middle stages.
            profile.setdefault("stage_limit", 3)
            if (profile.get("protocol") != "nexo-wan-v2" or profile.get("name") != name
                    or profile.get("coordinator") is not False
                    or type(profile["stage_limit"]) is not int
                    or not 2 <= profile["stage_limit"] <= MAX_STAGES
                    or (member.sample and profile != member.sample[0])
                    or not all(type(profile.get(k)) is int for k in ("first_capacity", "capacity"))
                    or not 0 <= profile["first_capacity"] <= profile["capacity"] <= 24
                    or not all(0 < profile.get(k, 0) <= 1e12
                               for k in ("peak_mib", "ram_mib", "forward_ms", "backward_ms"))
                    or profile["peak_mib"] > profile["ram_mib"]):
                raise ValueError("Incompatible calibration")
            metrics["fast"] = member.peer.fast
            member.sample = profile, metrics
            member.measured_at = monotonic()
        except (OSError, ValueError, TypeError, KeyError):
            self._retire(name, member)

    async def refresh(self, age=30.):
        """Remeasure stale routes in parallel, only at a drained training barrier."""
        now = monotonic()
        self.nodes()
        pending = [self._calibrate(name, member, samples=2)
                   for name, member in self._members.items()
                   if member.sample and not member.peer.job and now - member.measured_at >= age]
        if pending:
            await asyncio.gather(*pending)

    def _retire(self, name, member):
        # A delayed callback from an old connection cannot evict a replacement.
        if self._members.get(name) is not member:
            return
        del self._members[name]
        peer = member.peer
        self._retired.append((name, peer.session))
        if self._peers.get(name) is peer:
            del self._peers[name]
        if peer.job and not peer.job.reply.done():
            peer.job.reply.set_exception(ConnectionError("Participant disconnected"))
        peer.pending.set()
        if member.probe and not member.probe.done() and member.probe is not asyncio.current_task():
            member.probe.cancel()

    def nodes(self):
        active = super().nodes()
        for name, member in list(self._members.items()):
            if self._peers.get(name) is not member.peer:
                self._retire(name, member)
        return active

    def available(self):
        self.nodes()
        return {n: m.sample for n, m in self._members.items() if m.sample is not None}

    def address(self, name):
        self.nodes()
        member = self._members.get(name)
        return member.address if member and member.sample is not None else None

    async def call(self, node, meta, arrays, timeout=60):
        member = self._members.get(node)
        if not member or (member.sample is None and meta["op"] != "probe"):
            raise ConnectionError("No measured participant")
        if member.interrupted:
            timeout = min(timeout, 2)
        try:
            result = await super().call(node, meta, arrays, timeout)
        except asyncio.CancelledError:
            self._retire(node, member)
            raise
        except OSError as exc:
            self._retire(node, member)
            raise ConnectionError("Swarm stage unavailable") from exc
        if (self.demo and self.after_forward is not None and meta["step"] == 1
                and meta["stage"] == 0 and meta["op"] in ("forward", "bundle_head")):
            callback, self.after_forward = self.after_forward, None
            member.interrupted = True
            await callback(node)
        return result

    def freeze(self):
        self._frozen = True

    async def finish(self):
        self.freeze()
        probes = list(self._probes)
        for task in probes:
            task.cancel()
        await asyncio.gather(*probes, return_exceptions=True)
        meta = dict(run=secrets.token_hex(16), attempt=secrets.token_hex(16), stage=0,
                    step=0, op="finish")
        try:
            await asyncio.gather(*(self.call(n, meta, {}, timeout=3) for n in self.available()),
                                 return_exceptions=True)
        finally:
            for name, member in list(self._members.items()):
                self._retire(name, member)
