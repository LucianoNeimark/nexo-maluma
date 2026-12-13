"""One session's local pipeline preflight, separate from per-run parity."""
import asyncio
from fastapi import HTTPException

LOCAL_CUTS = {(0, 12, 24), (0, 8, 16, 24)}
STEPS = 2


def local_layout(state):
    """The reference script only checks two layouts of the local 24-layer model."""
    if not state or state.get("status") not in {"idle", "completed", "stopped"}:
        return None
    metrics = state.get("metrics") or {}
    if metrics.get("mode") != "local_processes" or metrics.get("parity_passed") is False:
        return None
    cuts = [0]
    for i, stage in enumerate(state.get("stages") or []):
        if (stage.get("index") != i or stage.get("node") != f"local-{i}"
                or stage.get("from") != cuts[-1] or type(stage.get("to")) is not int
                or stage.get("status") not in {"ready", "stopped"}):
            return None
        cuts.append(stage["to"]+1)
    return tuple(cuts) if tuple(cuts) in LOCAL_CUTS else None


async def verify(cuts):
    """Only run bundled code with fixed demo batches, no user paths or remote peers."""
    try:
        from scripts.split_parity import run
        async with asyncio.timeout(105):
            result = await run(STEPS)
        matches = [item for item in result["comparisons"] if tuple(item["cuts"]) == cuts
                   and item["mode"] == "local_processes" and item["first_stage_changed"] is True]
        if (result["parity_passed"] is not True or result["mode"] != "local_processes"
                or result["steps"] != STEPS or len(matches) != 1):
            raise ValueError
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError, TimeoutError):
        raise HTTPException(422, "Could not verify this layout. Check MLX and the local model files.") from None
    return dict(cuts=cuts, steps=STEPS, mode="local_processes", seconds=round(result["elapsed_s"], 3))


def for_planning(state, proof):
    # Leave the engine's metrics untouched. Only the local plan sees this check.
    if not proof or local_layout(state) != proof["cuts"]:
        return state
    def ready(items):
        return [dict(item, status="ready") if item.get("status") == "stopped" else item
                for item in items or []]
    return dict(state, stages=ready(state["stages"]), workers=ready(state.get("workers")),
                local_check=True)
