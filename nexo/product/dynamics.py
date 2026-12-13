"""One-step FedAvg forecasts. Only aggregate metrics from matching runs."""
import re
from statistics import median

from .world import positive


def valid(row):
    if not isinstance(row, dict) or row.keys() != {"run", "key", "elapsed", "correct", "total"}:
        return False
    times, scores, total = row["elapsed"], row["correct"], row["total"]
    return (all(isinstance(row[k], str) and re.fullmatch("[0-9a-f]{64}", row[k])
                for k in ("run", "key"))
            and type(total) is int and 0 < total <= 10_000
            and isinstance(times, list) and 1 <= len(times) <= 12
            and all(positive(x) and x >= .000001 for x in times)
            and all(b > a for a, b in zip(times, times[1:]))
            and isinstance(scores, list) and len(scores) == len(times) + 1
            and all(type(n) is int and 0 <= n <= total for n in scores))


def pace(times):
    # The first checkpoint includes baseline evaluation. Ignore it as soon
    # as a normal interval is available.
    if len(times) == 1:
        return times[0]
    return median([b - a for a, b in zip(times, times[1:])][-3:])


def predict(priors, current):
    """Fit a conditional median transition for 'continue with the same group'.

    Learn changes in validation hits and ratios of next latency to recent
    pace. Two independent histories must have reached this same state.
    No tuning, held-out labels, or future checkpoints of the target run.
    """
    if not valid(current):
        return None
    step = len(current["elapsed"])
    hits = current["correct"][-1]
    matches = {}
    for row in priors:
        if (not valid(row) or row["key"] != current["key"] or row["run"] == current["run"]
                or row["total"] != current["total"] or len(row["elapsed"]) <= step
                or row["correct"][step] != hits):
            continue
        matches[row["run"]] = row
    if len(matches) < 2:
        return None

    intervals, gains = [], []
    recent = pace(current["elapsed"])
    for row in list(matches.values())[-12:]:
        times = row["elapsed"]
        duration = times[step] - times[step - 1]
        intervals.append(recent * (duration / pace(times[:step])))
        gains.append(row["correct"][step + 1] - hits)
    return dict(round=step + 1, seen=len(gains), total=current["total"],
                seconds=round(median(intervals), 3), correct=hits + median(gains),
                seconds_range=[round(min(intervals), 3), round(max(intervals), 3)],
                correct_range=[hits + min(gains), hits + max(gains)])


def backtest(rows):
    """Replay in recorded order. Each completed run becomes visible only after scoring."""
    priors, errors = {}, []
    for row in rows:
        if not valid(row) or row["run"] in priors:
            continue
        times, scores = row["elapsed"], row["correct"]
        for step in range(1, len(times)):
            prefix = dict(row, elapsed=times[:step], correct=scores[:step+1])
            forecast = predict(priors.values(), prefix)
            if forecast:
                interval = times[step] - times[step-1]
                errors.append((abs(forecast["seconds"] - interval),
                               abs(pace(prefix["elapsed"]) - interval),
                               abs(forecast["correct"] - scores[step+1]),
                               abs(scores[step] - scores[step+1])))
        priors[row["run"]] = row
    result = {"runs": len(priors), "predictions": len(errors)}
    if errors:
        keys = ("seconds_mae", "pace_mae", "correct_mae", "unchanged_mae")
        result.update({k: round(sum(col) / len(col), 3) for k, col in zip(keys, zip(*errors))})
    return result
