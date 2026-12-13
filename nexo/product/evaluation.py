"""Calibrate on eval, make one promotion decision on test and exercise the demo."""

import asyncio
import math
import time
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import Field, StringConstraints

from examples.product.sample import support
from examples.product.sample.mock_provider import MockOpenAI

from .datasets import LABELS, Payload, load_split
from .economics import cost_per_correct
from .replacement import API, TIMEOUT_S, Trial, ask, valid_score

# Fixed before any data is loaded. These are demo requirements, not guarantees.
GATE = dict(min_accuracy=.80, min_class_accuracy=.60, min_local_accuracy=.85,
            min_coverage=.50, max_p95_ms=1500, max_accuracy_drop=.05)
THRESHOLDS = (.50, .60, .70, .80, .85, .90, .95, .99)
RunId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,96}$")]
Cost = Annotated[float, Field(ge=0, le=1e9)]


class Totals(Payload):
    """Optional total USD for this test sample, never assumed from mock usage."""
    original: Cost | None = None
    base: Cost | None = None
    tuned: Cost | None = None


class Evaluation(Payload):
    task_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    run: RunId
    engine: Literal["fedavg", "pipeline"] = "fedavg"
    costs: Totals = Field(default_factory=Totals)


class Switch(Payload):
    mode: Literal["off", "shadow", "active"]
    percent: int = Field(default=100, ge=0, le=100)
    run: RunId | None = None


class Ticket(Payload):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


def _client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 8765), raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1",
                             headers={"X-Nexo": "1"}, trust_env=False)


async def _check_state(client, request: Evaluation):
    try:
        async with asyncio.timeout(TIMEOUT_S):
            response = await client.get(API[request.engine] + "/state")
            response.raise_for_status()
            data = response.json()
    except (TimeoutError, httpx.HTTPError, ValueError, OSError, RecursionError):
        raise HTTPException(503, "Could not check the engine status.") from None
    if (not isinstance(data, dict) or data.get("status") != "completed"
            or data.get("run") != request.run or data.get("task_id") != request.task_id):
        raise HTTPException(409, "This task and version are not ready. Refresh the run status.")
    # FedAvg v2 keeps the approved model live while a new candidate is evaluated.
    if request.engine == "fedavg" and data.get("candidate_run") == request.run:
        return {"task_id": request.task_id, "candidate_run": request.run}
    if data.get("available_run", request.run) != request.run:
        raise HTTPException(409, "The available model belongs to a different run.")
    return {}


async def _base(client, text, selector):
    # v1 /predict evaluates the base plus any available adapter. Ignore the
    # adapter and explicitly attribute p95 to that whole request.
    start = time.perf_counter()
    try:
        async with asyncio.timeout(TIMEOUT_S):
            response = await client.post("/api/predict", json={"text": text, **selector})
            if response.status_code == 409 and selector:
                raise HTTPException(409, "The task or candidate changed during the test.")
            response.raise_for_status()
            data = response.json()
            if selector and isinstance(data, dict) and data.get("available_run") != selector["candidate_run"]:
                raise HTTPException(409, "The engine returned a different version for comparison.")
            base = data.get("base") if isinstance(data, dict) else None
            if (isinstance(base, dict) and base.get("label") in LABELS
                    and valid_score(base.get("confidence"))):
                return dict(label=base["label"], route="local",
                            latency_ms=(time.perf_counter() - start) * 1000)
    except (TimeoutError, httpx.HTTPError, ValueError, OSError, RecursionError):
        pass
    return None


async def _original(text):
    client = MockOpenAI()
    start = time.perf_counter()
    result = await support.classify(text, client)
    return dict(**result, route="original", telemetry=client.telemetry,
                latency_ms=(time.perf_counter() - start) * 1000)


async def calibrate(client, request: Evaluation, rows: list[dict], selector=None) -> dict:
    scores = []
    for row in rows:
        d = await ask(client, request.engine, request.run, row["text"], .25, selector)
        if d.label is None:
            raise HTTPException(409, "The engine returned an invalid prediction during calibration.")
        scores.append((d.confidence, d.label == row["label"]))
    options = []
    for threshold in THRESHOLDS:
        selected = [correct for score, correct in scores if score >= threshold]
        accuracy = sum(selected) / len(selected) if selected else 0.0
        options.append((accuracy >= GATE["min_local_accuracy"], len(selected), accuracy, threshold))
    # Maximize coverage among eligible candidates. Break ties conservatively.
    passed, accepted, accuracy, threshold = max(options)
    return dict(threshold=threshold, samples=len(rows), accuracy=accuracy,
                coverage=accepted / len(rows), passed=passed, split="eval")


def summarize(results, cost: float | None) -> dict:
    """Pair each result with its expected class. Keep no tickets or predictions."""
    if not results:
        return dict(available=False, samples=0, correct=0, accuracy=None, coverage=None,
                    p95_ms=None, cost_per_correct_usd=None, by_class={})
    per_class = {key: dict(samples=0, correct=0) for key in LABELS}
    local = local_correct = errors = provider_calls = 0
    times = []
    for truth, result in results:
        hit = truth == result["label"]
        per_class[truth]["samples"] += 1
        per_class[truth]["correct"] += hit
        if result["route"] == "local":
            local += 1
            local_correct += hit
        if result.get("reason") not in (None, "low_confidence"):
            errors += 1
        times.append(result["latency_ms"])
        provider_calls += len(result.get("telemetry", []))
    for row in per_class.values():
        row["accuracy"] = row["correct"] / row["samples"] if row["samples"] else None
    correct = sum(r["correct"] for r in per_class.values())
    n = len(times)
    return dict(available=True, samples=n, correct=correct, accuracy=correct / n, coverage=local / n,
                local_accuracy=local_correct / local if local else None, errors=errors,
                p95_ms=sorted(times)[math.ceil(.95 * n) - 1], by_class=per_class,
                mock_provider_calls=provider_calls, provider_charged_usd=0.0,
                cost_per_correct_usd=cost_per_correct(cost, correct), total_usd=cost)


def rejection_reasons(metrics, calibration):
    tuned, original = metrics["tuned"], metrics["original"]
    reasons = []
    if not calibration["passed"]:
        reasons.append("No threshold met the local accuracy target during calibration.")
    if tuned["accuracy"] < GATE["min_accuracy"]:
        reasons.append("Test accuracy fell below the minimum.")
    if tuned["accuracy"] + GATE["max_accuracy_drop"] < original["accuracy"]:
        reasons.append("Accuracy dropped too far below the original baseline.")
    if tuned["coverage"] < GATE["min_coverage"]:
        reasons.append("Local coverage fell below the minimum.")
    if (tuned["local_accuracy"] or 0) < GATE["min_local_accuracy"]:
        reasons.append("Accuracy on local responses fell below the minimum.")
    if tuned["p95_ms"] > GATE["max_p95_ms"]:
        reasons.append("p95 latency exceeded the limit.")
    if tuned["errors"]:
        reasons.append("The engine returned invalid responses or errors.")
    for label, row in tuned["by_class"].items():
        if row["accuracy"] is None or row["accuracy"] < GATE["min_class_accuracy"]:
            reasons.append(f"The {label} category has no test cases or too few correct answers.")
    return reasons


def _pr(report):
    row = report["metrics"]["tuned"]
    verdict = "Approved for the local copy" if report["passed"] else "Activation blocked"
    return (
        "## Test Nexo on the support example\n\n"
        f"Engine `{report['engine']}`, run `{report['run']}`. "
        f"Calibration on the evaluation set selected a {report['threshold']:.0%} confidence threshold. "
        f"The held-out test recorded {row['correct']:,}/{row['samples']:,} correct answers, "
        f"{row['coverage']:.1%} local coverage, and {row['p95_ms']:,.1f} ms p95 latency. {verdict}.\n\n"
        "The simulated provider bills no calls. Cost per correct answer requires "
        "reported costs. The scanned repository remains unchanged.\n\n"
        "Run `python -m pytest tests/test_product_replacement.py tests/test_product_eval.py`. "
        "Start in shadow mode. If the checks pass, enable Nexo for a share of requests. "
        "Select **Roll back** to restore `support.py` in the local copy.\n"
    )


async def _benchmark(client, trial, tests, costs):
    records = {"original": [], "base": [], "tuned": []}
    for row in tests:
        text, expected = row["text"], row["label"]
        records["original"].append((expected, await _original(text)))
        if records["base"] is not None:
            base = await _base(client, text, trial.selector)
            if base is None:
                records["base"] = None  # Do not report a biased subset.
            else:
                records["base"].append((expected, base))
        tuned = await trial.resolve(client, text)
        if tuned["reason"] == "run_mismatch":
            raise HTTPException(409, "The version changed during the test.")
        records["tuned"].append((expected, tuned))
    metrics = {name: summarize(results, getattr(costs, name)) for name, results in records.items()}
    metrics["base"]["latency_scope"] = "/api/predict"
    return metrics


async def evaluate(client, runs, request):
    selector = await _check_state(client, request)
    evaluation = load_split(runs, request.task_id, "eval")
    calibration = await calibrate(client, request, evaluation, selector)
    tests = load_split(runs, request.task_id, "test")
    # The test-only copy stays private until all checks pass and is returned
    # disabled. The panel never routes live traffic through this try block.
    trial = Trial(runs, request.engine, request.run, calibration["threshold"], selector)
    trial.switch("active", 100)
    try:
        metrics = await _benchmark(client, trial, tests, request.costs)
        await _check_state(client, request)
    finally:
        trial.switch("off", 0)
    reasons = rejection_reasons(metrics, calibration)
    report = dict(run=request.run, engine=request.engine, task_id=request.task_id,
                  threshold=trial.threshold, split="test", gate=GATE, calibration=calibration,
                  passed=not reasons, reasons=reasons, metrics=metrics, simulated_provider=True,
                  diff=trial.diff, artifact=trial.folder.name, mode="off", percent=0)
    report["pr_text"] = _pr(report)
    (trial.folder / "PR.md").write_text(report["pr_text"], encoding="utf-8")
    return trial, report


def router(admin, runs: Path) -> APIRouter:
    routes = APIRouter()
    busy = asyncio.Lock()
    trial, report, pinned = None, None, None

    @routes.get("/evaluation")
    async def latest():
        return report

    @routes.post("/evaluate")
    async def compare(body: Evaluation):
        nonlocal trial, report, pinned
        if busy.locked():
            raise HTTPException(409, "An evaluation is already in progress.")
        async with busy, _client(admin) as client:
            try:
                candidate, result = await evaluate(client, runs, body)
            except ValueError:
                raise HTTPException(422, "Invalid task or support example.") from None
            if trial:
                trial.switch("off", 0)
            trial, report, pinned = candidate, result, body
            return report

    @routes.post("/replacement")
    async def switch(body: Switch):
        if trial is None:
            raise HTTPException(409, "Evaluate the example first.")
        if body.mode != "off":
            if body.run is not None and body.run != trial.run:
                raise HTTPException(409, "This evaluation belongs to another run.")
            if body.mode == "active" and not report["passed"]:
                raise HTTPException(409, "The final test blocked activation.")
            if body.mode == "active" and body.percent == 0:
                raise HTTPException(422, "Select Roll back to route 0% of traffic to Nexo.")
            if busy.locked():
                raise HTTPException(409, "An evaluation or routing change is in progress.")
            current = trial.version
            async with busy, _client(admin) as client:
                await _check_state(client, pinned)
                if trial.version != current:
                    raise HTTPException(409, "The change was rolled back.")
        trial.switch(body.mode, body.percent if body.mode == "active" else 0)
        report.update(mode=trial.mode, percent=trial.percent)
        return report

    @routes.post("/resolve")
    async def resolve(body: Ticket):
        if trial is None:
            raise HTTPException(409, "Evaluate the example first.")
        async with _client(admin) as client:
            return await trial.resolve(client, body.text)

    return routes
