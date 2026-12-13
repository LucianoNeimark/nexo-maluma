"""Public dashboard regression checks. These transforms do not modify the local UI."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from examples.product.cloud.production import prepare

WEB = Path(__file__).resolve().parents[1] / "web"


def public(name):
    return prepare(name, (WEB / name).read_text())


def test_public_routes_use_only_offered_inputs():
    html = public("index.html")
    assert len(set(re.findall(r'\bid="([^"]+)"', html))) == len(re.findall(r'\bid="([^"]+)"', html))
    for field in ("upload-train", "upload-eval", "upload-test", "provenance", "data-consent",
                  "flow-play", "flow-stop", "flow-resume", "validate", "test", "message",
                  "audit-results", "telemetry-file", "telemetry", "metrics-consent", "engine"):
        assert f'id="{field}"' in html
    assert 'id="flow-play" disabled' in html
    assert all(not t.strip() for t in re.findall(r"<textarea[^>]*>(.*?)</textarea>", html, re.S))
    for phrase in ("synthetic", "simulation", "sample", "demo", "hipotetico", "soporte.py",
                   "support.py", "source-kind", "scan-submit", "examples", "comunidad",
                   "data-screen=\"deploy\"", "costos", "change-diff", "Me cobraron"):
        assert phrase.lower() not in html.lower()


def test_only_uploaded_data_can_start_a_run():
    app, product = public("app.js"), public("product.js")
    assert 'location.hash = "#producto"' in app
    assert 'command("start"' not in app
    assert 'api("predict",' in app and "candidate_run:run" in app
    assert all(marker not in app for marker in ("task-sample", "comunidad", "community.js",
                                                "simulate()", "const examples", "Mi paquete"))
    assert all(marker not in product for marker in ('"scan"', "tasks/demo", 'kind:"sample"',
                                                    'value === "demo"', "data-community-example"))
    assert 'product("uploads",{authorized:true,source})' in product
    assert 'if(!source || !$("#data-consent").checked)' in product
    assert 'const parts = ["train", "eval", "test"]' in product
    assert 'if(task?.source!=="upload"' in product
    guard = product.index('if(task?.source!=="upload"')
    for marker in ('const body = {rounds,task_id:task.task_id}', 'product("play",body)',
                   'request(engineURL()+"start",body)'):
        assert product.index(marker) > guard
    assert all(f'engineURL()+"{op}"' in product for op in ("start", "stop", "resume"))


def test_review_uses_only_observed_measurements():
    review = public("review.js")
    assert "tuned.local_accuracy" in review and "tuned.coverage" in review
    assert "tuned.accuracy" not in review and "metrics.original" not in review
    assert "telemetry-file" in review and "authorized:true" in review
    for marker in ("simulated", "demo", "projection", "replacement", "change-diff", "resolve-result"):
        assert marker not in review.lower()
    assert "paintLocations" in public("globe.js")
    assert "buenosAires" not in public("globe.js")
    assert "Replay rounds" not in public("forecast.js")
    assert "choose(selected)" in public("forecast.js")
    assert "demo" not in public("community.js")
    assert "scenario(" not in public("strategy.js")


def test_transform_fails_closed_on_layout_drift():
    html = (WEB / "index.html").read_text()
    with pytest.raises(ValueError):
        prepare("index.html", html.replace('id="costos"', 'id="changed"'))
    assert prepare("logo.svg", "unchanged") == "unchanged"


@pytest.mark.skipif(not shutil.which("node"), reason="JavaScript syntax checks require Node")
def test_generated_module_syntax_and_literal_dom_selectors():
    html = public("index.html")
    for name in ("app.js", "product.js", "review.js", "board.js", "globe.js", "contribute.js", "forecast.js"):
        js = public(name)
        subprocess.run(["node", "--input-type=module", "--check"], input=js, text=True, check=True)
        for element in re.findall(r'\$\("#([\w-]+)"\)', js):
            # Dynamically inserted dialogs keep their own markup inside app.js.
            assert f'id="{element}"' in html or f'id="{element}"' in js
