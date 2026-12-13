"""Product routes. The VPN worker app never receives this mount."""
import hashlib
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from starlette.routing import Mount

from nexo.weights import ROOT

from . import datasets, distribution, economics, evaluation, planner
from .guard import local_app
from .scan import scan_files
from .source import inspect_source


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["sample", "github", "local"]
    repo: str = Field(default="", max_length=2048)
    ref: str = Field(default="HEAD", max_length=160)


def analyze(request: Source):
    if request.kind == "sample":
        name = "examples/product/sample/support.py"
        code = (ROOT / name).read_text(encoding="utf-8")
        result = dict(sha=hashlib.sha256(code.encode()).hexdigest(), files=1,
                      candidates=scan_files({name: code}), warnings=[])
    else:
        try:
            result = inspect_source(request.kind, request.repo, request.ref)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

    # Rank on compatibility and confidence. Volume and prices come only from the caller.
    occurrences = {}
    for candidate in result["candidates"]:
        location = f"{result['sha']}:{candidate['path']}:{candidate['line']}"
        ordinal = occurrences.get(location, 0)
        occurrences[location] = ordinal + 1
        candidate["id"] = hashlib.sha256(f"{location}:{ordinal}".encode()).hexdigest()[:16]
        compatible = candidate["task"] == "support_classification"
        candidate["priority"] = (2 if compatible else 1 if candidate["task"] == "classification" else 0)
        if candidate["dynamic"]:
            candidate["priority"] = -1
    confidence = {"high": 0, "medium": 1, "low": 2}
    result["candidates"].sort(key=lambda c: (-c["priority"], confidence.get(c["confidence"], 3)))
    return dict(result, kind=request.kind, planner=True)


def install(admin: FastAPI, *, runs: Path) -> None:
    app = local_app()
    reports = distribution.Reports(ROOT / "runs", runs)

    @app.get("/distribution")
    def latest_distribution():
        return {"measurement": reports.latest()}

    @app.post("/scan")
    def scan(source: Source):
        return analyze(source)

    app.include_router(datasets.router(Path(runs)))
    app.include_router(economics.router())
    app.include_router(evaluation.router(admin, Path(runs)))
    app.include_router(planner.router(admin, Path(runs)))
    # Mount ahead of the catch-all even when a v1 dev launcher has already added it.
    routes = admin.router.routes
    index = next((i for i, item in enumerate(routes) if isinstance(item, Mount) and item.path == ""), len(routes))
    routes.insert(index, Mount("/api/product", app=app, name="product"))
