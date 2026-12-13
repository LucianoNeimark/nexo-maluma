"""Two-phase, capacity-only Qwen 14B placement over the private worker transport."""
import asyncio
import secrets
from time import monotonic

from nexo.pipeline.large import QWEN14
from nexo.pipeline.transport import identity
from .swarm_budget import fits
from .swarm_capacity import select, stage_cost
from .swarm_hub import SwarmHub


class BudgetHub(SwarmHub):
    """The first RPC in this session measures memory/disk, not an MLX training step."""

    decision = None

    async def call(self, node, meta, arrays, timeout=60):
        if meta["op"] == "finish":
            meta = dict(meta, decision=self.decision)
        return await super().call(node, meta, arrays, timeout)

    async def _calibrate(self, name, member):
        member.sample = True


class Offer:
    """The operator provides a local measurement callback. No weight downloads or writes."""

    def __init__(self, table, read):
        self.table, self.read = table, read
        self.pending = self.accepted = self.last = None
        self.finished = False

    def execute(self, meta, arrays):
        key = identity(meta)
        if self.finished or arrays:
            raise ValueError("Unexpected placement request")
        op = key["op"]
        if op == "finish":
            self.finished = True
            if self.accepted and meta.get("decision") != self.attempt[1]:
                self.accepted = None
            return {"finished": True}, {}
        if meta.get("revision") != QWEN14["revision"]:
            raise ValueError("Unknown model revision")
        attempt = key["run"], key["attempt"]
        if op == "probe":
            self.pending = self.accepted = None
            self.last = self.read()
            self.attempt = attempt
            return {"offer": dict(self.last)}, {}
        if not self.last or self.attempt != attempt:
            raise ValueError("Stale offer")
        if op == "propose":
            local = stage_cost(self.table, meta["cuts"], key["stage"], self.last["cached"])
            self.pending = None
            if local == meta["cost"] and fits(self.read(), local):
                self.pending = local
            return {"ready": self.pending is not None}, {}
        if op == "confirm" and self.pending and self.pending["stage"] == key["stage"]:
            self.accepted = self.pending if fits(self.read(), self.pending) else None
            self.pending = self.last = None
            return {"ready": self.accepted is not None}, {}
        raise ValueError("Invalid placement phase")


async def _round(hub, local, peers):
    run = dict(run=secrets.token_hex(16), attempt=secrets.token_hex(16), step=0,
               revision=QWEN14["revision"])

    async def send(name, operation, stage=0, **data):
        meta = dict(run, stage=stage, op=operation, **data)
        if name == "B":
            answer, arrays = await asyncio.to_thread(local.execute, meta, {})
        else:
            answer, arrays = await hub.call(name, meta, {}, timeout=12)
        if arrays or not isinstance(answer, dict):
            raise ValueError("Expected a capacity reply")
        return answer

    async def broadcast(*requests):
        # Finish outstanding RPCs before probing again, including when one peer leaves.
        replies = await asyncio.gather(*requests, return_exceptions=True)
        for reply in replies:
            if isinstance(reply, BaseException):
                raise reply
        return replies

    names = ["B", *sorted(peers)]
    answers = await broadcast(*(send(n, "probe") for n in names))
    profiles = {n: reply.get("offer") for n, reply in zip(names, answers)}
    plan = await asyncio.to_thread(select, local.table, profiles)
    if plan is None:
        return None
    selected = plan["stages"]
    for op in ("propose", "confirm"):
        acks = await broadcast(*(send(n, op, i, cuts=plan["cuts"], cost=plan["nodes"][n])
                                 for i, n in enumerate(selected)))
        if (not all(reply.get("ready") is True for reply in acks)
                or not (set(selected) - {"B"}).issubset(hub.available())):
            return None
    hub.decision = run["attempt"]
    return plan


async def agree(hub, coordinator_offer, *, wait=90, progress=print):
    """Collect independent offers, recompute costs at each end and require unanimous ACKs.

    A result is an instantaneous preflight, never a reservation or permission to
    download. The training runtime must verify its own layout and limits again.
    """
    if type(wait) not in (int, float) or not 0 < wait <= 3600:
        raise ValueError("Invalid wait time")
    deadline = monotonic() + wait
    last = None
    while monotonic() < deadline:
        peers = set(hub.available())
        if len(peers) < 2:
            notice = f"Esperando participantes · {len(peers)} de 2"
        else:
            try:
                async with asyncio.timeout(max(0., deadline - monotonic())):
                    plan = await _round(hub, coordinator_offer, peers)
                if plan is not None:
                    return plan
                notice = "Sin reparto confirmado. Vuelvo a medir la RAM y el disco."
            except (ConnectionError, TimeoutError):
                notice = "Cambió el grupo. Recalculando el reparto."
        if last != notice and progress:
            progress(notice)
        last = notice
        await asyncio.sleep(min(.25 if len(peers) < 2 else 2., max(0., deadline - monotonic())))
    raise TimeoutError("No hubo tres nodos con capacidad confirmada. No se descargaron pesos.")
