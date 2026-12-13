"""A single, measured Qwen 0.5B session. The coordinator owns the middle stage."""
import asyncio
import json
import secrets
from dataclasses import asdict

from nexo.pipeline.engine import mode
from nexo.pipeline.profile import MVP, profile
from nexo.pipeline.runtime import Handler
from nexo.pipeline.transport import Hub
from .wan import Link, Node, plans
from .wan_bundle import execute_bundle
from .wan_fit import fit
from .wan_probe import ProbeHandler, measure


class LabHub(Hub):
    """Only accept the requested roles. Once ready, pin them to this session."""

    def __init__(self, token, workers, delay_ms=0):
        super().__init__(token)
        self.workers = tuple(workers)
        self.delay_s = delay_ms / 2000
        self.pinned = {}
        self.training_calls = {}

    async def call(self, node, meta, arrays, timeout=60):
        result = await super().call(node, meta, arrays, timeout=timeout)
        op = meta["op"]
        if op in {"bundle_head", "bundle_tail", "bundle_grad", "bundle_forward",
                  "bundle_backward", "backward",
                  "update", "snapshot", "replica"} or (op == "forward" and meta["train"]):
            counts = self.training_calls.setdefault(meta["run"], {}).setdefault(node, {})
            counts[op] = counts.get(op, 0) + 1
        return result

    async def _route(self, meta, arrays):
        name = meta.get("name")
        if name not in self.workers or (self.pinned and
                                       self.pinned[name] != (meta.get("machine"), meta.get("session"))):
            raise ValueError("Unexpected participant")
        # Optional loopback experiment only. Includes the poll and result ACK.
        delay = self.delay_s if name == "C" else 0
        if delay:
            await asyncio.sleep(delay)
        response = await super()._route(meta, arrays)
        if delay:
            await asyncio.sleep(delay)
        return response

    def pin(self, demo):
        peers = self.nodes()
        if set(peers) != set(self.workers):
            raise RuntimeError("Missing participant")
        detected = mode([*self.workers, None], peers)
        if detected != ("local_processes" if demo else "physical_macs"):
            raise RuntimeError("Expected distinct Macs on VPN or one Mac for the loopback demo")
        self.pinned = {n: (p.machine, p.session) for n, p in self._peers.items()}
        return detected


class Participant:
    """Keep the local layer limit binding even if the coordinator sends a bad plan."""

    def __init__(self, info, replicas):
        self.limit = info["capacity"]
        self.first_limit = info.get("first_capacity", self.limit)
        self.stage = Handler(replicas)
        self.handler = ProbeHandler(self.stage, dict(info, protocol="nexo-wan-v2"))
        self.finished = False

    def execute(self, meta, arrays):
        op = meta["op"]
        if self.finished:
            raise ValueError("Session has ended")
        if op == "finish":
            if arrays or self.stage.model is not None:
                raise ValueError("Invalid finish")
            self.finished = True
            return {"finished": True}, {}
        if op in ("bundle_head", "bundle_tail", "bundle_grad", "bundle_forward", "bundle_backward"):
            return execute_bundle(self.stage, meta, arrays)
        if op == "init":
            cuts, index = meta["cuts"], meta["stage"]
            if (not isinstance(cuts, list) or not cuts or cuts[-1] != 24 or profile(cuts) != MVP
                    or type(index) is not int or not 0 <= index < len(cuts) - 1
                    or index == (len(cuts) - 1) // 2
                    or cuts[index + 1] - cuts[index] > (self.limit if index else self.first_limit)):
                raise ValueError("Assignment is outside the local budget")
        return self.handler.execute(meta, arrays)


def _node(name, data):
    if (data.get("protocol") not in ("nexo-wan-v1", "nexo-wan-v2") or data.get("name") != name
            or data.get("coordinator") is not (name == "B")
            or any(type(data.get(k)) not in (int, float) or not 0 < data[k] <= 1e12
                   for k in ("peak_mib", "ram_mib", "forward_ms", "backward_ms"))
            or data["peak_mib"] > data["ram_mib"]):
        raise ValueError("Unusable calibration")
    return Node(**{k: data.get(k) for k in Node.__dataclass_fields__})


def rank(profiles, measurements, steps, use_all, transport="auto"):
    """Compare the unconstrained winner and the layout requested for this trial."""
    if "B" not in profiles or set(profiles) - {"B"} != set(measurements):
        raise ValueError("Missing link measurement")
    nodes = [_node(name, data) for name, data in profiles.items()]
    links = [Link(name, "B", m["rtt_ms"], m["up_mbps"], m["down_mbps"])
             for name, m in measurements.items()]
    if transport not in ("standard", "bundled", "auto"):
        raise ValueError("Unknown transport")
    standard = plans(nodes, links, steps)
    modes = {"standard": standard}
    capable = all(profiles[n]["protocol"] == "nexo-wan-v2" for n in measurements)
    if capable and transport != "standard":
        modes["bundled"] = plans(nodes, links, steps, bundled=True)
    if transport == "bundled" and not capable:
        raise ValueError("Bundled transport requires updated workers")

    # Retain standard on ties. Both schedules compare exactly the same cuts.
    best = {}
    for protocol, options in modes.items():
        for p in options:
            size = len(p.stages)
            if size == 1 and protocol == "bundled":
                continue
            if size > 1 and protocol == "standard" and transport == "bundled":
                continue
            if size not in best or p.ms < best[size][0].ms:
                best[size] = p, protocol
    if not best or (use_all and len(nodes) not in best):
        raise RuntimeError("No layout fits. Check the tested layer limits and eligible roles.")
    ordered = sorted(best.values())
    chosen, protocol = best[len(nodes)] if use_all else ordered[0]
    return chosen, dict(candidates=len(standard), transport=protocol, policy="all" if use_all else "auto",
                        best_by_size=[dict(asdict(p), transport=t) for p, t in ordered],
                        selected=asdict(chosen))


async def coordinate(hub, local, directory, *, demo, steps, use_all, compare, samples,
                     profile_only, progress, transport="auto", benchmark=False):
    if compare and not profile_only and local["first_capacity"] < 24:
        raise ValueError("The reference requires 24 layers on B")
    connected = hub.pin(demo)
    progress(f"{connected} · measuring {', '.join(hub.workers)} ↔ B")
    profiles, links = {"B": local}, {}
    # Concurrent measurements include competition for the coordinator's uplink.
    async with asyncio.TaskGroup() as group:
        jobs = {name: group.create_task(measure(hub, name, samples)) for name in hub.workers}
    for name, job in jobs.items():
        info, m = job.result()
        profiles[name], links[name] = info, m
        progress(f"{name} ↔ B · RTT ~{m['rtt_ms']:.1f} ms · p95 ~{m['p95_ms']:.1f} ms · "
                 f"up {m['up_mbps']:.1f} / down {m['down_mbps']:.1f} Mb/s from {name}")
    if benchmark and (not use_all or profile_only or
                      any(profiles[n]["protocol"] != "nexo-wan-v2" for n in links)):
        raise ValueError("A benchmark needs all participants on the current version")
    chosen, ranking = rank(profiles, links, steps, use_all, transport)
    progress(f"{ranking['candidates']} eligible layouts · fastest estimate "
             f"{'/'.join(ranking['best_by_size'][0]['stages'])}")
    progress(f"Transport {ranking['transport']} · selected {','.join(chosen.stages)} · cuts {','.join(map(str, chosen.cuts))} · "
             f"estimated {chosen.ms / 1000:.2f} s for {steps} steps, excluding setup and eval")
    report = dict(connected=connected, steps=steps, profiles=profiles, links=links,
                  synthetic_rtt_c_ms=hub.delay_s * 2000, ranking=ranking, training=None)
    (directory / "plan.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not profile_only:
        options = {}
        if ranking["transport"] == "bundled" or benchmark:
            options = dict(bundled=ranking["transport"] == "bundled", benchmark=benchmark)
        report["training"] = await fit(chosen, hub, directory, steps, progress=progress,
                                       baseline=compare and len(chosen.stages) > 1, **options)
    return report


async def finish(hub):
    """A lost final notification must not invalidate a verified training result."""
    meta = dict(run=secrets.token_hex(16), attempt=secrets.token_hex(16),
                stage=0, step=0, op="finish")
    ack = await asyncio.gather(*(hub.call(name, meta, {}, timeout=4) for name in hub.workers),
                               return_exceptions=True)
    return [name for name, reply in zip(hub.workers, ack)
            if not isinstance(reply, tuple) or reply[0].get("finished") is not True]
