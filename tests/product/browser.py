"""Local UI contract checks. The browser receives static files and synthetic API responses only.

Run with the dev panel already started:
    .venv/bin/python tests/product/browser.py --url http://127.0.0.1:8876
Optionally set CHROMIUM_PATH to a local Chromium or headless shell.
"""

import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Page, Route, expect, sync_playwright

TASK = "a" * 32
RUN = "b" * 32
CONFLICT = "El checkpoint cambió. Actualizá la corrida."
STATIC = {"/contribute.js", "/community.js", "/community.css", "/", "/index.html", "/app.js", "/product.js", "/report.js", "/review.js",
          "/style.css", "/product.css", "/dm-sans.woff2", "/icons.svg",
          "/geist.woff2", "/geist-mono.woff2", "/board.css", "/board.js",
          "/globe.js", "/earth-dots.json", "/places.css", "/places.js", "/topology.css", "/forecast.css", "/forecast.js", "/strategy.css", "/strategy.js",
          "/logo.svg", "/hub.svg", "/laptop.svg", "/favicon.ico"}


def chromium_path():
    if path := os.getenv("CHROMIUM_PATH"):
        return str(Path(path).expanduser())
    cache = Path.home() / "Library/Caches/ms-playwright"
    shells = cache.glob("chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell")
    local = max(shells, key=lambda path: path.stat().st_mtime, default=None)
    return str(local) if local else None  # Otherwise use Playwright's own bundled executable.


def state(status="idle"):
    return dict(status=status, run=None if status == "idle" else RUN, round=0, rounds=8,
                bytes=262144, elapsed=0, samples=160, history=[], mode="local", error=None,
                workers=[dict(id="1", name="Mock A", chip="CPU", status="ready")])


def evaluation():
    stats = dict(samples=4, correct=4, coverage=1, accuracy=1, p95_ms=5,
                 cost_per_correct_usd=None, by_class={"pagos": {"accuracy": 1}})
    return dict(mode="off", percent=0, engine="fedavg", task_id=TASK, run=RUN, threshold=.9,
                passed=True, reasons=[], diff="parche simulado", pr_text="PR de prueba",
                calibration={"samples": 4}, metrics=dict(original=stats, base=stats, tuned=stats),
                gate=dict(min_accuracy=.8, min_class_accuracy=.6, min_coverage=.5,
                          min_local_accuracy=.85, max_p95_ms=1500))


class Coordinator:
    def __init__(self, origin, product):
        self.origin = origin
        self.posts = []
        self.errors = []
        self.report = None
        self.preview = None
        self.forecast = None
        self.measurement = None
        self.candidate = "mock-call"
        self.main = state()
        self.pipeline = dict(state(), task_id=None, checkpoint=None,
                             stages=[dict(index=0, node="Mock A", status="ready",
                                          peak_mib=None, **{"from": 0, "to": 7})],
                             metrics=dict(mode="local_processes", step=None, loss=None,
                                          tokens_s=None, transfer_bytes=None, parity_passed=None))
        self.resumes = 0
        if product:
            self.main["capabilities"] = dict(product=True, pipeline=True, resume=True)

    def handle(self, route: Route):
        request = route.request
        url = urlsplit(request.url)
        path = url.path
        if f"{url.scheme}://{url.netloc}" != self.origin:
            self.errors.append("Unexpected origin")
            return route.abort()
        # No unmocked write, unknown API or credential-bearing request can reach the server.
        if request.method == "GET" and path in STATIC:
            return route.continue_()
        if request.method == "GET" and path in ("/api/state", "/api/pipeline/state"):
            return route.fulfill(json=self.main if path == "/api/state" else self.pipeline)
        if request.method == "GET" and path == "/api/product/distribution":
            return route.fulfill(json={"measurement": self.measurement})
        if request.method == "GET" and path == "/api/product/evaluation":
            return route.fulfill(body=json.dumps(self.report), content_type="application/json")
        if (request.method != "POST" or request.headers.get("x-nexo") != "1"
                or not request.headers.get("content-type", "").startswith("application/json")
                or len(request.post_data_buffer or b"") > 8192):
            self.errors.append(f"Unexpected request {request.method} {path}")
            return route.abort()

        self.posts.append((path, request.post_data_json))
        if path == "/api/predict":
            example = {"label": "pagos", "confidence": .95, "tokens": 12,
                       "probabilities": {"pagos": .95, "envios": .02, "devoluciones": .01, "cuenta": .02}}
            return route.fulfill(json={"base": example, "tuned": None, "available_run": None})
        if path == "/api/start":
            self.main.update(status="training", run=RUN)
            return route.fulfill(json=self.main)
        if path == "/api/product/scan":
            candidate = dict(path="sample/support.py", line=16, provider="openai", model="gpt-4o-mini",
                             task="support_classification", contract="envios | pagos | devoluciones | cuenta",
                             confidence="high", dynamic=False, wrappers=["classify"], id=self.candidate,
                             evidence="OpenAI · cuatro etiquetas")
            return route.fulfill(json=dict(kind="sample", files=1, sha="1" * 64,
                                           candidates=[candidate], warnings=[], planner=self.preview is not None))
        if path == "/api/product/forecast" and self.forecast is not None:
            return route.fulfill(json=self.forecast)
        if path == "/api/product/plan" and self.preview is not None:
            return route.fulfill(json=self.preview)
        if path == "/api/product/tasks/demo":
            return route.fulfill(json=dict(task_id=TASK, counts={"train": 160, "eval": 40, "test": 40}))
        if path == "/api/product/evaluate":
            self.report = evaluation()
            return route.fulfill(json=self.report)
        if path == "/api/product/replacement":
            body = request.post_data_json
            self.report.update(mode=body["mode"], percent=body["percent"])
            if body["mode"] == "active":
                return route.abort("failed")  # Activation succeeded before the reply was lost.
            return route.fulfill(json=self.report)
        if path == "/api/pipeline/start":
            self.pipeline.update(status="training", task_id=TASK, run=RUN, round=3)
        elif path == "/api/pipeline/stop":
            self.pipeline.update(status="stopped", checkpoint=dict(id="c1", round=3, rounds=8,
                                                                  resumable=True, partitions=3))
        elif path == "/api/pipeline/resume":
            self.resumes += 1
            if self.resumes == 1:
                self.pipeline["checkpoint"]["id"] = "fresh-checkpoint"
                return route.fulfill(status=409, json={"detail": CONFLICT})
            if self.resumes == 2:
                return route.abort("failed")
            self.pipeline.update(status="training", round=4, history=[{"accuracy": None}])
            self.pipeline["metrics"].update(step=4, parity_passed=True)
            if self.resumes == 4:
                return route.abort("failed")  # Resume reached the motor. State must be checked.
        else:
            self.errors.append(f"Unexpected POST {path}")
            return route.abort()
        return route.fulfill(json=self.pipeline)


def landing(page: Page, api: Coordinator):
    page.emulate_media(reduced_motion="reduce")
    page.goto(api.origin + "/")
    expect(page.locator("#inicio")).to_be_visible()
    expect(page.locator("#board-feed")).to_contain_text("Mock A")
    expect(page.locator("#log-nodes")).to_have_text("1")
    expect(page.locator("#home-start")).to_have_attribute("href", "#entrenamiento")
    expect(page.locator("nav :is(a,button)")).to_have_text(["Entrenar", "Aportar"])
    page.locator("#board-connect").click()
    expect(page.locator("#modalTitle")).to_have_text("Sumar otra Mac")
    page.keyboard.press("Escape")
    page.wait_for_function("""() => {
      const c = document.getElementById('globe')
      return c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(x=>x)
    }""", timeout=5000)
    for width in (1440, 850, 390, 320):
        page.set_viewport_size({"width": width, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert page.locator("nav").evaluate("el => el.scrollWidth <= el.clientWidth")
    page.locator('[data-log="rounds"]').click()
    expect(page.locator("#board-feed")).to_contain_text("al empezar a entrenar")
    page.locator('[data-log="version"]').click()
    expect(page.locator("#board-feed")).to_contain_text("Qwen")
    page.locator("#home-contribute").click()
    expect(page.locator("#contribute")).to_be_visible()
    page.keyboard.press("Escape")
    page.locator("#home-start").click()
    expect(page.locator("#entrenamiento")).to_be_visible()
    expect(page.locator("#distribution")).to_be_hidden()
    page.locator("#configure").click()
    page.locator("#product-link").click()
    expect(page.locator("#producto")).to_be_visible()
    assert not api.posts


def invite(page: Page, api: Coordinator):
    api.main.update(mode="vpn", vpn_url="http://100.100.100.101:8766")
    api.main["workers"][0].update(local=True)
    page.add_init_script("""Object.defineProperty(navigator, "clipboard", {
        value: {writeText: async text => {window.copied = text}}
    })""")
    page.goto(api.origin + "/#entrenamiento")
    expect(page.locator("#configure")).to_be_enabled()
    page.locator("#join").click()
    expect(page.locator("#guest-status")).to_contain_text("Esperando")
    page.locator("#copy-invitation").click()
    expect(page.locator("#share-status")).to_contain_text("Copiado")
    shared = page.evaluate("window.copied")
    assert shared.endswith("https://nexo-rondas.vercel.app/#aportar")
    assert "Nexo-Nodo.zip" in shared and "100.100.100.101" not in shared
    api.main["workers"].append(dict(id="2", local=False, name="Otra Mac", chip="CPU", status="ready"))
    expect(page.locator("#guest-status")).to_contain_text("Otra Mac")
    api.main["workers"][-1]["status"] = "offline"
    expect(page.locator("#guest-status")).to_contain_text("Esperando")
    page.evaluate("() => { navigator.clipboard.writeText = async () => { throw Error() } }")
    page.locator("#copy-invitation").click()
    expect(page.locator("#share-status textarea")).to_have_value(shared)
    assert not api.posts


def distribution(page: Page, api: Coordinator):
    api.measurement = dict(local=True, steps=2, trained=True, parity=True, measured_at=1797183043,
                           candidates=24, links=[{"from": "A", "to": "B", "rtt_ms": 1.238}],
                           stages=[{"node": "A", "from": 0, "to": 5}, {"node": "B", "from": 6, "to": 23}])
    api.main.update(status="training", run=RUN, round=1)
    api.main["workers"][0].update(status="training")
    api.main["workers"].append(dict(id="2", name="Mock B", chip="CPU", status="done", samples=72))
    page.goto(api.origin + "/#entrenamiento")
    card = page.locator("#distribution")
    expect(card).to_contain_text("Una Mac · 2 procesos")
    expect(card).to_contain_text("1,238 ms")
    expect(card.locator(".layer-key span")).to_have_text(["A 0–5", "B 6–23"])
    expect(page.locator("#map .net-flow")).to_have_count(1)
    expect(page.locator("#map .net-done")).to_contain_text("72")
    expect(page.locator("#mapfoot progress")).to_have_attribute("value", "72")
    card.locator("summary").click()
    expect(card).to_contain_text("coincidió exactamente")
    for width in (320, 390, 840, 1280):
        page.set_viewport_size({"width": width, "height": 920})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert card.evaluate("e => e.scrollWidth <= e.clientWidth")
    api.main.update(status="completed")
    expect(page.locator("#map .net-flow")).to_have_count(0)
    expect(page.locator("#mapfoot progress")).to_have_count(0)
    assert not api.posts


def world_model(page: Page, api: Coordinator):
    page.goto(api.origin + "/#entrenamiento")
    chart = page.locator("#world-model")
    expect(page.locator("#configure")).to_be_enabled()
    expect(chart).to_be_hidden()
    assert not api.posts
    step = dict(round=2, before=10, correct=15, total=25, seconds=3.25, seen=3,
                actual=None, actual_seconds=None)
    api.main.update(run=RUN, task_id=TASK, status="training", checkpoint=dict(round=1))
    api.forecast = dict(run=RUN, dynamics=dict(steps=[step]))
    expect(chart.locator("#wm-source")).to_contain_text("Live forecast")
    expect(chart.locator(".expected")).to_contain_text("15")
    expect(chart.locator(".observed")).to_contain_text("Waiting")
    step.update(actual=14, actual_seconds=4.1)
    expect(chart.locator(".observed strong")).to_contain_text("14")
    steps = api.forecast["dynamics"]["steps"]
    steps.append(dict(step, round=3, actual=17))
    expect(chart.locator(".observed strong")).to_contain_text("17")
    chart.get_by_role("button", name="Round 2", exact=True).click()
    expect(chart.locator(".observed strong")).to_contain_text("14")
    page.keyboard.press("ArrowRight")
    expect(chart.locator(".observed strong")).to_contain_text("17")
    chart.locator("#wm-replay").click()
    expect(chart.locator(".wm-round")).to_contain_text("Round 2")
    chart.locator("#wm-replay").click()
    expect(chart.locator("#wm-replay")).to_contain_text("Replay")
    page.goto(api.origin + "/#producto")
    expect(page.locator("#producto #world-model")).to_be_visible()
    api.forecast["run"] = "stale"
    expect(chart).to_be_hidden()
    assert all(route == "/api/product/forecast" for route, body in api.posts)


def comparison(page: Page, api: Coordinator):
    page.set_viewport_size({"width": 340, "height": 770})
    api.main["capabilities"]["business"] = True
    page.goto(api.origin + "/#probar")
    expect(page.locator("#examples [aria-pressed=true]")).to_have_text("Pagos")
    page.locator("#test").click()
    expect(page.locator(".compare-row")).to_have_count(4)
    expect(page.locator("#predictions")).to_contain_text("95%")
    expect(page.locator("#predictions")).to_contain_text("Entrená un modelo")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.locator("#examples button").last.click()
    expect(page.locator("#predictions")).not_to_contain_text("95%")
    page.goto(api.origin + "/#costos")
    expect(page.locator("#simulation")).to_contain_text("$0.02")
    page.locator("#volume").fill("50000")
    expect(page.locator("#simulation")).to_contain_text("$0.40")
    page.locator("#volume").fill("0")
    expect(page.locator("#simulation")).to_contain_text("valid volumes")
    assert api.posts[0][0] == "/api/predict" and len(api.posts) == 1


def locations(page: Page, api: Coordinator):
    page.emulate_media(reduced_motion="reduce")
    api.main["workers"].append(dict(id="2", name="Mock B", chip="CPU", status="ready"))
    page.goto(api.origin + "/")
    board = page.locator("#board-feed")
    caption = page.locator("#map-caption")
    expect(board.locator("[data-place=set]")).to_have_count(2)
    expect(caption).to_contain_text("Ilustración")
    board.locator("[data-place=set]").first.click()
    page.locator("#places-search").fill("Buenos Aires")
    page.locator("#places-search").press("Enter")
    expect(board.locator("[data-place=focus]")).to_have_count(2)
    expect(caption).to_contain_text("Argentina")
    expect(page.locator("#globe")).to_have_attribute("aria-label", re.compile(r"Buenos Aires, Argentina ×2"))
    api.main["mode"] = "vpn"
    page.reload()
    expect(board.locator("[data-place=set]")).to_have_count(2)
    expect(caption).to_contain_text("Ilustración")
    for i, city in enumerate(["Córdoba", "Tokyo"]):
        board.locator("[data-place=set]").nth(i).click()
        page.locator("#places-search").fill("cordoba" if i == 0 else city)
        page.locator("#places-results button").first.click()
        expect(board.locator("[data-place=focus]").nth(i)).to_contain_text(city)
    expect(caption).to_contain_text("Japan")
    page.reload()
    expect(board.locator("[data-place=focus]")).to_have_count(2)
    board.locator("[data-place=focus]").last.click()
    expect(caption).to_contain_text("Japan")
    board.locator("[data-place=set]").last.click()
    page.locator("#places-remove").click()
    expect(caption).to_contain_text("Argentina")
    expect(board.locator("[data-place=focus]")).to_have_count(1)
    assert not api.posts


def legacy(page: Page, api: Coordinator):
    page.goto(api.origin + "/")
    expect(page.locator("#board-feed")).to_contain_text("Mock A")
    expect(page.locator("#home-contribute")).to_be_visible()
    page.locator("#home-start").click()
    expect(page.locator("#entrenamiento")).to_be_visible()
    expect(page.locator("#configure")).to_be_enabled()
    page.locator("#configure").click()
    expect(page.locator("#product-link")).to_have_count(0)
    expect(page.locator("#rounds")).to_have_value("8")
    page.locator("#confirm").click()
    expect(page.locator("#status")).to_have_text("Entrenando")
    assert api.posts == [("/api/start", {"rounds": 8})], api.posts


def shared_group(page: Page, api: Coordinator):
    api.preview = dict(engine=None, options=[], local=True, workers=1, scenarios=[],
                       reason="Busy with another job", saved=True)
    page.goto(api.origin + "/#producto")
    page.locator("#scan-submit").click()
    page.locator("[data-candidate]").click()
    expect(page.locator("#strategy-why")).to_have_text("Busy with another job")
    expect(page.locator("#flow-play")).to_be_disabled()
    # The shared lock changed without any change to the FedAvg state.
    api.preview.update(engine="fedavg", options=[dict(engine="fedavg", seconds=None)],
                       reason="The cluster is available")
    expect(page.locator("#strategy-why")).to_have_text("The cluster is available", timeout=9500)
    expect(page.locator("#flow-play")).to_be_enabled()
    assert all(p in ("/api/product/scan", "/api/product/plan") for p, _ in api.posts)


def pipeline(page: Page, api: Coordinator):
    page.goto(api.origin + "/#producto")
    expect(page.locator("#flow")).to_be_visible()
    expect(page.locator("#flow")).to_be_visible()
    page.locator("#scan-submit").click()
    page.locator("[data-candidate]").click()
    expect(page.locator("#selected-call")).to_contain_text("sample/support.py")
    page.locator("#engine").select_option("pipeline")
    view = page.locator("#run-view")
    expect(view).to_contain_text("Local processes")
    expect(view).to_contain_text("Stage 0")
    for title in ["Step", "Tokens per second", "Transfer", "Loss", "Parity"]:
        expect(view.locator(".line").filter(has_text=title).locator("strong")).to_have_text("—")
    expect(view).not_to_contain_text(re.compile(r"NaN|undefined|null"))

    page.locator("#flow-play").click()
    status = page.locator("#run-state")
    expect(status).to_have_text("Training")
    expect(page.locator("#engine")).to_be_disabled()
    page.locator("#flow-stop").click()
    expect(status).to_have_text("Stopped")
    expect(view).to_contain_text("c1")

    resume = page.locator("#flow-resume")
    alert = page.locator("#flow-alert")
    resume.click()
    expect(alert).to_have_text(CONFLICT)
    expect(view).to_contain_text("fresh-checkpoint")
    resume.click()
    expect(alert).to_contain_text("No response")
    expect(resume).to_be_enabled()
    resume.click()
    expect(status).to_have_text("Training")
    expect(alert).to_be_hidden()
    expect(view).to_contain_text("Verified")
    expect(view).not_to_contain_text(re.compile(r"NaN|undefined|null"))
    page.locator("#flow-stop").click()
    expect(status).to_have_text("Stopped")
    resume.click()
    expect(alert).to_contain_text("No response")
    expect(status).to_have_text("Training")
    expect(resume).to_be_hidden()
    expect(page.locator("#flow-stop")).to_be_enabled()
    assert api.posts == [
        ("/api/product/scan", {"kind": "sample", "repo": "", "ref": "HEAD"}),
        ("/api/product/tasks/demo", {}),
        ("/api/pipeline/start", {"rounds": 8, "task_id": TASK}),
        ("/api/pipeline/stop", {}),
        ("/api/pipeline/resume", {"checkpoint_id": "c1"}),
        ("/api/pipeline/resume", {"checkpoint_id": "fresh-checkpoint"}),
        ("/api/pipeline/resume", {"checkpoint_id": "fresh-checkpoint"}),
        ("/api/pipeline/stop", {}),
        ("/api/pipeline/resume", {"checkpoint_id": "c1"}),
    ], api.posts


def review(page: Page, api: Coordinator):
    api.main.update(status="completed", task_id=TASK, run=RUN, round=8)
    page.goto(api.origin + "/#producto")
    page.locator("#scan-submit").click()
    page.locator("[data-candidate]").click()
    page.locator("#validate").click()
    page.locator("#review-change").click()
    page.locator("#rollout").press("End")
    page.locator("#activate").click()
    expect(page.locator("#flow-alert")).to_contain_text("No response")
    expect(page.locator("#mode-live")).to_contain_text("100%")

    audit = page.locator('[data-step="audit"]')
    deploy = page.locator('[data-step="deploy"]')
    api.pipeline.update(status="completed", task_id=TASK, run=RUN, round=8)
    page.locator('[data-step="train"]').click()
    page.locator("#engine").select_option("pipeline")
    expect(page.locator("#run-view")).to_contain_text("Pipeline")
    expect(audit).to_be_disabled()
    expect(page.locator("#mode-live")).to_contain_text("Different selection")
    page.locator("#engine").select_option("fedavg")
    expect(audit).to_be_enabled()

    for key in ["run", "task_id"]:
        previous = api.main[key]
        api.main[key] = "c" * 32
        page.reload()
        expect(page.locator("#mode-live")).to_contain_text("Different selection")
        expect(audit).to_be_disabled()
        expect(deploy).to_be_enabled()
        expect(page.locator("#change-diff")).to_be_empty()
        api.main[key] = previous

    api.report["engine"] = "pipeline"
    page.reload()
    expect(audit).to_be_enabled()
    expect(page.locator("#engine")).to_have_value("pipeline")
    expect(page.locator("#evaluation-note")).to_contain_text("Pipeline")
    api.report["engine"] = "fedavg"
    page.reload()
    expect(audit).to_be_enabled()
    deploy.click()
    expect(page.locator("#mode-live")).to_contain_text("100%")
    expect(page.locator("#rollout")).to_have_value("100")
    expect(page.locator("#change-diff")).to_contain_text("parche simulado")

    page.locator('[data-step="source"]').click()
    api.candidate = "different-call"
    page.locator("#scan-submit").click()
    page.locator("[data-candidate]").click()
    expect(audit).to_be_disabled()
    expect(page.locator("#validate")).to_be_disabled()
    deploy.click()
    expect(page.locator("#activate")).to_be_disabled()
    expect(page.locator("#shadow")).to_be_disabled()
    expect(page.locator("#mode-live")).to_contain_text("Different selection")
    expect(page.locator("#change-diff")).to_be_empty()
    page.locator("#rollback").click()
    expect(deploy).to_be_disabled()
    assert api.report["mode"] == "off"
    assert [data["mode"] for path, data in api.posts if path.endswith("/replacement")] == ["active", "off"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8876")
    origin = parser.parse_args().url.rstrip("/")
    if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?", origin):
        parser.error("Se requiere el origen del panel local.")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=chromium_path())
        try:
            for scenario in (landing, locations, invite, distribution, world_model, comparison, legacy, pipeline, shared_group, review):
                api = Coordinator(origin, product=scenario is not legacy)
                page = browser.new_page(service_workers="block")
                page.set_default_timeout(6000)
                page.on("pageerror", lambda error: api.errors.append(str(error)))
                page.route("**/*", api.handle)
                try:
                    scenario(page, api)
                    assert not api.errors, api.errors
                    print(f"PASS {scenario.__name__} · POST simulados: {len(api.posts)}")
                finally:
                    page.close()
        finally:
            browser.close()


if __name__ == "__main__":
    main()
