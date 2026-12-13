"""Measure a stable Play run using the coordinator's checkpoint clock."""
from contextlib import ExitStack
import hashlib
import json
import os
import re

from .dynamics import pace, predict, valid
from .world import ACTIVE, fingerprint, workers


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_checkpoint(runs, checkpoint_id):
    # The standalone v1 panel has no checkpoint store.
    from nexo.checkpoints import Checkpoints

    return Checkpoints(runs, None).load(checkpoint_id)[0]


def profile(runs, meta, state):
    from nexo.tasks import MAX_MANIFEST_BYTES, _fingerprint, _read

    # The coordinator has already validated the splits and bound the manifest
    # to this checkpoint. Never reopen example files to build timing history.
    if not re.fullmatch("[a-f0-9]{32}", state["task_id"]):
        raise ValueError("Invalid task")
    with ExitStack() as stack:
        fd = None
        for name in (runs, "tasks", state["task_id"]):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=fd)
            stack.callback(os.close, fd)
        raw = _read(fd, "task.json", MAX_MANIFEST_BYTES)
    if _fingerprint(hashlib.sha256(raw).hexdigest()) != meta["fingerprint"]:
        raise ValueError("Task changed")
    hashes = json.loads(raw)["sha256"]
    recipe = _fingerprint([hashes["train.jsonl"], hashes["eval.jsonl"]])
    group = fingerprint("fedavg", state, state["samples"], state["rounds"])
    return digest([group, recipe, meta["partition_indices"]])


class Monitor:
    """Only a contiguous prefix can be scored. Stop observing on any ambiguity."""

    def __init__(self, runs, initial):
        self.runs = runs
        self.roster = {w.get("id") for w in workers(initial)}
        self.row = None
        self.forecast = None
        self.errors = []
        self.steps = []

    def observe(self, state, priors):
        if state["status"] not in ACTIVE | {"completed"}:
            raise ValueError("Interrupted run")
        if not self.roster or None in self.roster or self.roster != {w["id"] for w in workers(state)}:
            raise ValueError("Group changed")
        cp = state.get("checkpoint")
        previous = len(self.row["elapsed"]) if self.row else 0
        if not cp or cp["round"] == previous:
            return
        if cp["round"] != previous + 1:
            raise ValueError("Skipped checkpoint")
        meta = read_checkpoint(self.runs, cp["id"])
        if any(meta[k] != state[k] for k in ("run", "task_id", "revision", "rounds")):
            raise ValueError("Mismatched checkpoint")
        history = meta["history"]
        latest = history[-1]
        contributors = latest["contributions"]
        if (meta["round"] != cp["round"] or len(history) != cp["round"] + 1
                or latest["round"] != cp["round"] or latest["samples"] != state["samples"]
                or self.roster != {c["worker"] for c in contributors}
                or any(c["attempts"] != 1 for c in contributors)):
            raise ValueError("Incomplete or retried round")
        if not self.row:
            self.row = dict(run=digest(state["run"]), key=profile(self.runs, meta, state),
                            elapsed=[], correct=[history[0]["correct"]], total=history[0]["total"])
        row = self.row
        row["elapsed"].append(meta["elapsed"])
        row["correct"].append(latest["correct"])
        if (not valid(row) or latest["total"] != row["total"]
                or row["correct"] != [h["correct"] for h in history]):
            raise ValueError("Invalid measurement")
        if self.forecast:
            duration = row["elapsed"][-1] - row["elapsed"][-2]
            self.steps[-1].update(actual=latest["correct"], actual_seconds=round(duration, 3))
            self.errors.append((abs(duration - self.forecast["seconds"]),
                                abs(duration - pace(row["elapsed"][:-1])),
                                abs(latest["correct"] - self.forecast["correct"])))
        self.forecast = predict(priors, row) if cp["round"] < state["rounds"] else None

        if self.forecast:
            self.steps.append(dict(round=self.forecast["round"], before=latest["correct"],
                                   total=row["total"], seen=self.forecast["seen"],
                                   correct=self.forecast["correct"], seconds=self.forecast["seconds"],
                                   actual=None, actual_seconds=None))

    def report(self):
        report = dict(next=self.forecast, scored=len(self.errors), steps=[s.copy() for s in self.steps])
        if self.errors:
            timing, baseline, hits = zip(*self.errors)
            report.update(seconds_mae=round(sum(timing) / len(timing), 3),
                          pace_mae=round(sum(baseline) / len(baseline), 3),
                          correct_mae=round(sum(hits) / len(hits), 2))
        return report
