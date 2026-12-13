"""Local UI contract checks. The browser receives static files and synthetic API responses only.

Run with the dev panel already started:
    .venv/bin/python tests/product/browser.py --url http://127.0.0.1:8876
Optionally set CHROMIUM_PATH to a local Chromium or headless shell.
"""

import argparse
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Page, Route, expect, sync_playwright

TASK = "a" * 32
RUN = "b" * 32
CONFLICT = "El checkpoint cambió. Actualizá la corrida."
STATIC = {"/", "/index.html", "/app.js", "/product.js", "/report.js", "/review.js",
          "/style.css", "/product.css", "/dm-sans.woff2", "/icons.svg",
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


class Coordinator:
    def __init__(self, origin, product):
        self.origin = origin
        self.posts = []
        self.errors = []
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
        if (request.method != "POST" or request.headers.get("x-nexo") != "1"
                or not request.headers.get("content-type", "").startswith("application/json")
                or len(request.post_data_buffer or b"") > 8192):
            self.errors.append(f"Unexpected request {request.method} {path}")
            return route.abort()

        self.posts.append((path, request.post_data_json))
        if path == "/api/start":
            self.main.update(status="training", run=RUN)
            return route.fulfill(json=self.main)
        if path == "/api/product/scan":
            candidate = dict(path="sample/support.py", line=16, provider="openai", model="gpt-4o-mini",
                             task="support_classification", contract="envios | pagos | devoluciones | cuenta",
                             confidence="high", dynamic=False, wrappers=["classify"], id="mock-call",
                             evidence="OpenAI · cuatro etiquetas")
            return route.fulfill(json=dict(kind="sample", files=1, sha="1" * 64,
                                           candidates=[candidate], warnings=[]))
        if path == "/api/product/tasks/demo":
            return route.fulfill(json=dict(task_id=TASK, counts={"train": 160, "eval": 40, "test": 40}))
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
        else:
            self.errors.append(f"Unexpected POST {path}")
            return route.abort()
        return route.fulfill(json=self.pipeline)


def legacy(page: Page, api: Coordinator):
    page.goto(api.origin + "/#entrenamiento")
    expect(page.locator("#configure")).to_be_enabled()
    expect(page.locator("#product-link")).to_have_count(1)
    expect(page.locator("#product-link")).to_be_hidden()
    page.locator("#configure").click()
    expect(page.locator("#rounds")).to_have_value("8")
    page.locator("#confirm").click()
    expect(page.locator("#status")).to_have_text("Entrenando")
    assert api.posts == [("/api/start", {"rounds": 8})], api.posts


def pipeline(page: Page, api: Coordinator):
    page.goto(api.origin + "/#producto")
    expect(page.locator("#product-link")).to_be_visible()
    expect(page.locator("#flow")).to_be_visible()
    page.locator("#scan-submit").click()
    page.locator("[data-candidate]").click()
    expect(page.locator("#selected-call")).to_contain_text("sample/support.py")
    page.locator("#engine").select_option("pipeline")
    view = page.locator("#run-view")
    expect(view).to_contain_text("Procesos locales")
    expect(view).to_contain_text("Etapa 0")
    for title in ["Paso", "Tokens por segundo", "Transferencia", "Pérdida", "Paridad"]:
        expect(view.locator(".line").filter(has_text=title).locator("strong")).to_have_text("—")
    expect(view).not_to_contain_text(re.compile(r"NaN|undefined|null"))

    page.locator("#flow-play").click()
    status = page.locator("#run-state")
    expect(status).to_have_text("Entrenando")
    expect(page.locator("#engine")).to_be_disabled()
    page.locator("#flow-stop").click()
    expect(status).to_have_text("Detenido")
    expect(view).to_contain_text("c1")

    resume = page.locator("#flow-resume")
    alert = page.locator("#flow-alert")
    resume.click()
    expect(alert).to_have_text(CONFLICT)
    expect(view).to_contain_text("fresh-checkpoint")
    resume.click()
    expect(alert).to_contain_text("No hubo respuesta")
    expect(resume).to_be_enabled()
    resume.click()
    expect(status).to_have_text("Entrenando")
    expect(alert).to_be_hidden()
    expect(view).to_contain_text("Verificada")
    expect(view).not_to_contain_text(re.compile(r"NaN|undefined|null"))
    assert api.posts == [
        ("/api/product/scan", {"kind": "sample", "repo": "", "ref": "HEAD"}),
        ("/api/product/tasks/demo", {}),
        ("/api/pipeline/start", {"rounds": 8, "task_id": TASK}),
        ("/api/pipeline/stop", {}),
        ("/api/pipeline/resume", {"checkpoint_id": "c1"}),
        ("/api/pipeline/resume", {"checkpoint_id": "fresh-checkpoint"}),
        ("/api/pipeline/resume", {"checkpoint_id": "fresh-checkpoint"}),
    ], api.posts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8876")
    origin = parser.parse_args().url.rstrip("/")
    if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?", origin):
        parser.error("Se requiere el origen del panel local.")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=chromium_path())
        try:
            for scenario in (legacy, pipeline):
                api = Coordinator(origin, product=scenario is pipeline)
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
