"""Small empirical model of one group's training options. No inference or I/O."""
import hashlib
import heapq
import json
import math
from collections import defaultdict
from statistics import median

ACTIVE = {"training", "evaluating"}
AVAILABLE = {"ready", "done", "training"}
ENGINES = ("fedavg", "pipeline")


def positive(x):
    return type(x) in (int, float) and 0 < x < 1e12 and math.isfinite(x)


def workers(state):
    return [w for w in state.get("workers") or [] if w.get("status") in AVAILABLE
            and w.get("enabled", True) is True]


def fingerprint(engine, state, size, rounds):
    """Compare like with like, ignoring ephemeral process ids and user names."""
    hardware = defaultdict(list)
    for i, w in enumerate(workers(state)):
        hardware[w.get("device_id") or i].append(str(w.get("chip") or "?"))
    machines = sorted(sorted(chips) for chips in hardware.values())
    stages = [(s.get("from"), s.get("to")) for s in state.get("stages") or []]
    signature = [engine, state.get("mode"), state.get("revision"), size, rounds, machines,
                 stages, (state.get("metrics") or {}).get("mode")]
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def verified(state):
    result = (state.get("metrics") or {}).get("parity_passed")
    return result is True or (result is None and state.get("local_check") is True)


def observation(engine, state):
    """Use the reported wall clock, never the sum of overlapping worker times."""
    size, rounds, elapsed = (state.get(k) for k in ("samples", "rounds", "elapsed"))
    if (state.get("status") != "completed" or not state.get("run")
            or not positive(elapsed) or type(size) is not int or size <= 0
            or type(rounds) is not int or not 1 <= rounds <= 12
            or state.get("round") != rounds):
        return None
    if engine == "pipeline" and not verified(state):
        return None
    if engine == "fedavg":
        connected = {w.get("id") for w in workers(state)}
        if not connected:
            return None
        for step in state.get("history") or []:
            if step.get("contributions"):
                contributors = {c.get("worker") for c in step["contributions"]}
                if contributors != connected or any(c.get("attempts", 1) != 1 for c in step["contributions"]):
                    return None  # don't learn a stable group speed from a relay
    run = hashlib.sha256(f"{engine}:{state['run']}".encode()).hexdigest()
    return dict(run=run, key=fingerprint(engine, state, size, rounds), elapsed=elapsed)


def forecast(key, records):
    """Robust, bounded nearest-neighbour regression on identical group profiles."""
    times = {r["run"]: r["elapsed"] for r in records if r["key"] == key and positive(r["elapsed"])}
    recent = list(times.values())[-12:]
    return dict(seen=len(recent), seconds=round(median(recent), 3) if recent else None)


def option(engine, state, size, rounds, records, supports_resume):
    reason = None
    state = state or {}
    nodes = workers(state)
    if not state:
        reason = "This engine is unavailable on this cluster."
    elif state.get("status") not in {"idle", "completed", "stopped", "failed"}:
        reason = "The engine is busy or its status is unknown."
    elif engine == "pipeline":
        stages = state.get("stages") or []
        if not verified(state):
            reason = "Pipeline output still needs to match the reference model."
        elif not stages or any(s.get("status") not in {"ready", "done", "completed"}
                               or not s.get("node") for s in stages):
            reason = "Some stages are unassigned or offline."
        elif any(w.get("status") == "offline" or w.get("enabled") is False
                 for w in state.get("workers") or []):
            reason = "Pipeline reports offline nodes."
    elif not nodes:
        reason = "Connect at least one enabled node."
    elif not supports_resume and not len(nodes) <= size <= 160 * len(nodes):
        reason = "The v1 engine requires 1 to 160 examples per node."
    limit = state.get("max_samples")
    if positive(limit) and size > limit:
        reason = "The dataset exceeds the reported capacity."
    if state.get("memory_ok") is False:
        reason = "The model needs more memory than is available."
    estimate = forecast(fingerprint(engine, state, size, rounds), records)
    return dict(engine=engine, eligible=reason is None, reason=reason, **estimate)


def simulate(nodes, sizes, local):
    """List scheduling with one serial queue per reported device.

    Worker times include queueing on the local shared GPU; avoid multiplying
    them by the number of logical workers. This estimate is for remote use.
    """
    if local or not nodes:
        return None
    devices = defaultdict(list)
    for i, node in enumerate(nodes):
        if not positive(node.get("seconds")) or not positive(node.get("samples")):
            return None
        devices[node.get("device_id") or i].append(node["seconds"] / node["samples"])
    costs = sorted(median(values) for values in devices.values())
    queue = [(0., i, cost) for i, cost in enumerate(costs)]
    for rows in sizes:
        at, i, cost = heapq.heappop(queue)
        heapq.heappush(queue, (at + cost * rows, i, cost))
    return round(max(q[0] for q in queue), 3)


def scenarios(state, size, rounds, supports_resume):
    """Exercise a single worker leaving before round 1. Preserve logical shards."""
    group = workers(state)
    n = len(group)
    if not n or not supports_resume and not n <= size <= 160 * n:
        return []
    partitions = min(size, max(n, math.ceil(size / 160)))
    update = state.get("bytes")
    wire = 2 * partitions * rounds * (4 * math.ceil(update / 3)) if positive(update) else None
    per, extra = divmod(size, partitions)
    sizes = [per + (i < extra) for i in range(partitions)]
    vpn = state.get("mode") == "vpn"
    result = []
    for lost in (0, 1):
        left = n - lost
        feasible = left > 0 and (not lost or supports_resume)
        waves = math.ceil(partitions / left) if feasible else None
        # A loss could be any participating process. Show the slowest outcome.
        sets = [group[:i]+group[i+1:] for i in range(n)] if lost else [group]
        estimates = [simulate(g, sizes, not vpn) for g in sets] if feasible else []
        worst = max(estimates) if estimates and None not in estimates else None
        result.append(dict(lost=lost, compute_seconds=worst, workers=left, partitions=partitions, waves=waves,
                           payload_bytes=wire if feasible else None,
                           action="continue" if not lost else "redistribute" if feasible else "wait"))
    return result


def plan(main, pipeline, size, rounds, records):
    caps = main.get("capabilities") or {}
    resume = caps.get("resume") is True
    pipeline = pipeline if caps.get("pipeline") is True else None
    options = [option(engine, state, size, rounds, records, resume)
               for engine, state in zip(ENGINES, (main, pipeline))]
    busy = any((s or {}).get("status") in ACTIVE for s in (main, pipeline))
    ready = [o for o in options if o["eligible"]]
    if caps.get("pipeline") is True and pipeline is None:
        chosen, reason = None, "Nexo could not confirm Pipeline availability."
    elif busy:
        chosen, reason = None, "A run is in progress. Wait for it to finish."
    elif not ready:
        chosen, reason = None, "No engine is ready for this task."
    elif len(ready) == 1:
        chosen, reason = ready[0], "This is the only available engine that supports this task."
    elif all(o["seen"] >= 2 for o in ready):
        chosen = min(ready, key=lambda o: o["seconds"])
        reason = "This engine had the lowest median time on comparable runs in this cluster."
    else:
        chosen = ready[0]
        reason = "Nexo uses Data parallel until each engine has two comparable runs."
    group = workers(main)
    devices = {w["device_id"] for w in group if w.get("device_id")}
    return dict(engine=chosen["engine"] if chosen else None, reason=reason,
                options=options, rounds=rounds, samples=size, workers=len(group),
                local=main.get("mode") == "local", identified_devices=len(devices),
                scenarios=scenarios(main, size, rounds, resume))
