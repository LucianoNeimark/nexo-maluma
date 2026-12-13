"""Opt-in offline integration check for one real Qwen and six logical workers.

Run from the checkout with .venv/bin/python -B tests/product/cloud-mlx.py
Add --quality to test learning from MLX evaluations under controlled timings.
Add --scale for paired 20-worker, four-round runs instead of the dropout check.
Requires cached model weights, Apple Silicon/MLX and Node. No HTTP, deployment,
concurrent GPUs or real worker credentials. Only the final JSON goes to stdout.
"""
import argparse
import base64
from contextlib import contextmanager, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nexo.product import cloud_node as worker


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


@contextmanager
def coordinator():
    """Speak the Coordinator's actual request contract over private pipes."""
    args = ["node", str(Path(__file__).with_suffix(".mjs"))]
    with subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf8", env={"PATH": os.environ["PATH"]}) as proc:
        def request(op, *, expect=200, **body):
            proc.stdin.write(json.dumps(dict(op=op, **body), allow_nan=False) + "\n")
            proc.stdin.flush()
            response = json.loads(proc.stdout.readline())
            check(response["status"] == expect, f"{op} returned status {response['status']}, expected {expect}")
            return response.get("result")

        try:
            yield request
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        check(proc.returncode == 0, "Coordinator failed")


def protocol(request, **capabilities):
    corpus = worker._DIGESTS
    revision = worker.weights.REVISION

    def poll(node, kind=None, step=None):
        job = request("poll", id=node, revision=revision, corpus=corpus, **capabilities)["job"]
        if kind is None:
            check(job is None, "Unexpected job before start")
            return
        check(job and job["kind"] == kind and job["round"] == step, "Unexpected job")
        check(job.get("corpus") == corpus and job.get("revision") == revision, "Missing or invalid handshake")
        return job

    def submit(node, result):
        receipt = request(id=node, **result)
        check(receipt.get("accepted") and not receipt.get("duplicate"), "Result not accepted exactly once")

    return poll, submit


def verify_aggregate(model, total, updates, final):
    aggregate = np.frombuffer(base64.b64decode(final["adapter"], validate=True), dtype="<f4")
    # The JS reducer accumulates weighted float32 values in binary64 and
    # rounds once to float32. Use the same acceptance order in the oracle.
    reference = np.zeros(model.initial.shape, dtype=np.float64)
    for count, update in updates:
        reference += count * update.astype(np.float64)
    expected = (reference / total).astype("<f4")
    check(aggregate.tobytes() == expected.tobytes() and aggregate.any(), "Invalid weighted adapter")
    return aggregate


def run(request):
    nodes = [f"{i:032x}" for i in range(1, 7)]
    corpus, revision = worker._DIGESTS, worker.weights.REVISION
    poll, submit = protocol(request)
    for node in nodes:
        poll(node)
    request("start", rounds=1, target=0)
    initial = poll(nodes[0], "evaluate", 0)
    check(initial["adapter"] is None, "Expected base model")
    started = time.monotonic()
    # Each logical worker trains independently from the adapter in its job.
    # Model.train resets all LoRA B matrices and creates a fresh local optimizer.
    model, train, evaluation = worker._prepare()
    before = worker.compute(model, train, evaluation, initial)
    submit(nodes[0], before)
    jobs = [poll(node, "train", 1) for node in nodes]
    check([len(j["indices"]) for j in jobs] == [32, 32, 24, 24, 24, 24], "Expected uneven cold split")
    check(all(j["adapter"] is None for j in jobs), "Expected identical initial weights")

    accepted = []
    updates = []
    samples = dict.fromkeys(nodes, 0)

    def train_one(node, job, *, stale=None):
        result = worker.compute(model, train, evaluation, job)
        if stale:
            request(id=nodes[-1], **dict(result, lease=stale), expect=409)
        submit(node, result)
        accepted.extend(job["indices"])
        samples[node] += len(job["indices"])
        raw = base64.b64decode(result["adapter"], validate=True)
        updates.append((len(job["indices"]), np.frombuffer(raw, dtype="<f4")))

    train_one(nodes[0], jobs[0])
    dropped = jobs[-1]
    request("leave", id=nodes[-1])
    check(request("state")["done"] == 1, "A departure discarded accepted work")
    retry = poll(nodes[0], "train", 1)
    check(retry["indices"] == dropped["indices"] and retry["lease"] != dropped["lease"]
          and retry["adapter"] == dropped["adapter"], "The exact pending task was not reissued")
    for node, job in zip(nodes[1:-1], jobs[1:-1]):
        train_one(node, job)
    train_one(nodes[0], retry, stale=dropped["lease"])
    check(list(samples.values()) == [56, 32, 24, 24, 24, 0], "Incorrect task contribution counts")
    check(sorted(accepted) == list(range(len(train))), "Missing or duplicate training indices")

    final = poll(nodes[0], "evaluate", 1)
    aggregate = verify_aggregate(model, len(train), updates, final)
    after = worker.compute(model, train, evaluation, final)
    submit(nodes[0], after)
    state = request("state")
    check(state["status"] == "completed" and state["round"] == 1, "Round did not complete")
    check([(r["round"], r["correct"], r["total"], r["loss"]) for r in state["history"]] ==
          [(i, r["correct"], len(evaluation), r["loss"]) for i, r in enumerate([before, after])],
          "Coordinator history disagrees with the real evaluations")
    return dict(scope="one Mac, one MLX model, six sequential logical workers, in-memory JS CAS and logical clock",
                revision=revision, corpus=corpus, logical_workers=len(nodes),
                contributing_workers=sum(n > 0 for n in samples.values()), per_worker=list(samples.values()),
                accepted_sizes=[n for n, _ in updates], accepted_samples=len(accepted),
                unique_indices=len(set(accepted)), reissued_samples=len(retry["indices"]),
                stale_lease_rejected=True, adapter_elements=int(aggregate.size),
                adapter_sha256=hashlib.sha256(aggregate.tobytes()).hexdigest(), weighted_numpy_exact=True,
                evaluation_examples=len(evaluation), before_correct=before["correct"], before_loss=before["loss"],
                after_correct=after["correct"], after_loss=after["loss"], elapsed_s=time.monotonic()-started)


def scale_trial(request, model, train, evaluation, optimize):
    nodes = [f"{i:032x}" for i in range(1, 21)]
    poll, submit = protocol(request, maxPasses=5)
    passes = 5 if optimize else 1
    started = time.monotonic()
    for node in nodes:
        poll(node)
    request("start", rounds=4, target=0, optimize=optimize)
    current = None
    scores, coverage = [], []
    for step in range(5):
        if step:
            indices, updates = [], []
            for node in nodes:
                job = poll(node, "train", step)
                check(job.get("passes", 1) == passes, "Unexpected local pass count")
                check(job["adapter"] == current and len(job["indices"]) == 8, "Unexpected scale split")
                result = worker.compute(model, train, evaluation, job)
                check(result.get("passes", 1) == passes, "Worker did not confirm the requested passes")
                submit(node, result)
                indices.extend(job["indices"])
                raw = base64.b64decode(result["adapter"], validate=True)
                updates.append((len(job["indices"]), np.frombuffer(raw, dtype="<f4")))
            check(sorted(indices) == list(range(160)), "Missing or duplicate training indices")
            coverage.append(len(indices))
        final = poll(nodes[0], "evaluate", step)
        if step:
            verify_aggregate(model, len(train), updates, final)
        else:
            check(final["adapter"] is None, "Each trial must start from the base model")
        current = final["adapter"]
        measured = worker.compute(model, train, evaluation, final)
        submit(nodes[0], measured)
        scores.append((step, measured["correct"], len(evaluation), measured["loss"]))
    state = request("state")
    check(state["status"] == "completed" and state["round"] == 4, "Incomplete scale trial")
    check([(r["round"], r["correct"], r["total"], r["loss"]) for r in state["history"]] == scores,
          "Scale trial history disagrees with MLX evaluations")
    return dict(optimize=optimize, passes=passes, correct_by_round=[r[1] for r in scores],
                loss_by_round=[r[3] for r in scores], accepted_samples_by_round=coverage,
                weighted_numpy_exact=True, elapsed_s=time.monotonic()-started)


def quality_trial(request):
    """Five two-round runs. Only the probe timing is simulated, never a score."""
    model, train, evaluation = worker._prepare()
    poll, submit = protocol(request)
    results = []
    for trial in range(5):
        # New identities discard device timing, while the evaluated split
        # histories remain available for the same model, corpus and prefix.
        nodes = [f"{2*trial+i:032x}" for i in (1, 2)]
        for node in nodes:
            poll(node)
        request("start", rounds=2, target=0)
        for step in range(3):
            val = poll(nodes[0], "evaluate", step)
            if step:
                verify_aggregate(model, len(train), updates, val)
            submit(nodes[0], worker.compute(model, train, evaluation, val))
            if step == 2:
                break
            jobs = [poll(node, "train", step+1) for node in nodes]
            updates = []
            for i, (node, job) in enumerate(zip(nodes, jobs)):
                result = worker.compute(model, train, evaluation, job)
                if step == 0:
                    # 2.5 s of fixed cost plus a 2.5 or 4 s compute time.
                    # The last three trials have the exact same probe.
                    fast = trial >= 2 and i == 0
                    result["seconds"] = 2.5 if fast else 4
                    result["advanceMs"] = (4960 if fast else 6460) if i == 0 else (1500 if trial >= 2 else 0)
                submit(node, result)
                values = np.frombuffer(base64.b64decode(result["adapter"]), dtype="<f4")
                updates.append((len(job["indices"]), values))
        state = request("state")
        check(state["status"] == "completed", "Incomplete trial")
        f = state["forecasts"][-1]
        results.append(dict(sizes=f["sizes"], choice=f["choice"], correct=state["history"][-1]["correct"]))
        for node in nodes:
            request("leave", id=node)
    check([r["sizes"] for r in results[:4]] == [[80, 80], [80, 80], [96, 64], [96, 64]], "Probe drift")
    check(results[4]["choice"]["reason"] == "quality" and results[4]["correct"] > results[3]["correct"],
          "The measured quality advantage was not reproduced")
    return dict(scope="One MLX model, controlled timing, five trials, same 40 validation examples",
                trials=results)


def scale():
    prepared = worker._prepare()
    with coordinator() as send:
        baseline = scale_trial(send, *prepared, False)
    with coordinator() as send:
        optimized = scale_trial(send, *prepared, True)
    return dict(scope="one Mac, one MLX model, sequential jobs, fresh JS CAS per trial, logical clock",
                revision=worker.weights.REVISION, corpus=worker._DIGESTS, logical_workers=20,
                evaluation_examples=len(prepared[2]), rounds=4, baseline=baseline, optimized=optimized,
                sequential_elapsed_ratio=optimized["elapsed_s"] / baseline["elapsed_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quality", action="store_true", help="Learn from measured validation scores")
    mode.add_argument("--scale", action="store_true", help="Compare 1 vs 5 local passes on 20 logical IDs")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    with redirect_stdout(sys.stderr):
        if args.scale:
            report = scale()
        else:
            with coordinator() as send:
                report = quality_trial(send) if args.quality else run(send)
    print(json.dumps(report, indent=2, allow_nan=False))
