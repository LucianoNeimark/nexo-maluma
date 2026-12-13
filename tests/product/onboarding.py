"""First-visit regression for the packaged web UI. No live bridge, nodes or browser clipboard."""
import json
import mimetypes
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from browser import chromium_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.product.cloud.build import build

ORIGIN = "https://nexo-rondas.vercel.app"
PAIR = "http://127.0.0.1:18967/pair"


def check_fit(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for element in page.locator("dialog[open], #pair-help:not([hidden])").all():
        assert element.evaluate("e => e.scrollWidth <= e.clientWidth")


def exercise(browser, site, width, route_name, stale=False):
    errors = []
    context = browser.new_context(viewport={"width": width, "height": 800},
                                  service_workers="block", reduced_motion="reduce")
    policy = json.loads((site / "vercel.json").read_text())["headers"]
    headers = {h["key"]: h["value"] for rule in policy if rule["source"] == "/(.*)"
               for h in rule["headers"]}

    def serve(route):
        req = route.request
        url = urlsplit(req.url)
        if req.url == PAIR and req.method in {"OPTIONS", "POST"}:
            return route.abort("connectionrefused")
        if req.method == "GET" and f"{url.scheme}://{url.netloc}" == ORIGIN:
            asset = site / (url.path[1:] or "index.html")
            if asset.parent == site and asset.is_file():
                return route.fulfill(body=asset.read_bytes(), headers=headers,
                                     content_type=mimetypes.guess_type(asset)[0])
        errors.append(f"Unexpected request: {req.method} {url.path}")
        return route.abort()

    # Count the app's actual fetch calls independently of Chromium's CORS and
    # local-network permission checks. Never allow a call to leave this context.
    context.route("**/*", serve)
    context.add_init_script("""
        window.requests = [];
        const original = window.fetch.bind(window);
        window.fetch = (input, options) => {
            const req = new Request(input, options);
            if (req.method !== "GET" || req.url.startsWith(location.origin + "/api/"))
                window.requests.push([req.method, req.url]);
            return original(input, options);
        };
        Object.defineProperty(navigator, "clipboard", {
            value: {writeText: async text => {window.invitation = text}}
        });
    """)
    if stale:
        # Syntactically valid but unissued. A restore attempt would hit /rpc.
        context.add_init_script("""sessionStorage.setItem(
            'nexo.link.v1', JSON.stringify(['', 'A'.repeat(64)]))""")
    page = context.new_page()
    page.set_default_timeout(4500)
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(ORIGIN + "/" + route_name, wait_until="networkidle")
        dialog = page.locator("#contribute")
        if route_name == "#aportar":
            expect(dialog).to_be_visible()
            check_fit(page)
            expect(dialog.locator("input[type=password]")).to_have_count(0)
            dialog.locator("#ask-invite").click()
            expect(dialog.locator("#invite-copy")).to_contain_text("Copiado")
            message = page.evaluate("window.invitation")
            assert "Aportar-en-Nexo.command" in message and "privad" in message.lower()
            assert not re.search(r"[a-zA-Z0-9_-]{32,}|https?://|\d+\.\d+\.\d+\.\d+", message)
            # The package instructions can be directly visible or expandable.
            visible = dialog.inner_text()
            for details in dialog.locator("details").all():
                if not details.evaluate("d => d.open") and details.is_visible():
                    details.locator("summary").click()
                    visible += "\n" + dialog.inner_text()
            for text in ("Nexo Nodo", "Listo para entrenar", "Aporte recibido"):
                assert text in visible, text
            check_fit(page)
            page.keyboard.press("Escape")
            expect(dialog).to_be_hidden()
            expect(page.locator("#pair-contribute")).to_be_visible()
            expect(page).to_have_url(ORIGIN + "/#inicio")
            page.locator("#pair-contribute").click()
            expect(dialog).to_be_visible()
            assert page.evaluate("window.requests") == []
        else:
            help_box = page.locator("#pair-help")
            if route_name == "#entrenar":
                expect(help_box).to_be_visible()
                assert "Abrir Nexo Web.command" in help_box.inner_text()
            check_fit(page)
            if not route_name:
                expect(page.locator("#pair-team")).to_have_attribute("href", "/equipo/")
            target = page.locator("#retry-local" if route_name == "#entrenar" else "#pair-local")
            expect(target).to_be_visible()
            assert page.evaluate("window.requests") == []
            target.click()
            expect(help_box).to_be_visible()
            expect(page.locator("#retry-local")).to_be_visible()
            expect(page.locator("#pair-status")).to_contain_text("No encontramos")
            assert page.evaluate("window.requests") == [["POST", PAIR]]
            check_fit(page)
        assert len(context.pages) == 1
        assert not errors, errors
    finally:
        context.close()


if __name__ == "__main__":
    with TemporaryDirectory() as directory, sync_playwright() as pw:
        site = build(Path(directory) / "public")
        chromium = pw.chromium.launch(headless=True, executable_path=chromium_path())
        try:
            for width in (320, 1280):
                exercise(chromium, site, width, "#aportar")
                exercise(chromium, site, width, "#aportar", stale=True)
                exercise(chromium, site, width, "#entrenar")
                exercise(chromium, site, width, "")
                print(f"PASS · {width}px · Aportar, sesión vencida, entrenar e inicio sin conector")
        finally:
            chromium.close()
