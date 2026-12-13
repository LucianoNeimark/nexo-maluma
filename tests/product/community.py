"""Browser regression for training and contributing. No server, network, or GPU."""
import mimetypes
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from browser import Coordinator, STATIC, chromium_path

WEB = Path(__file__).resolve().parents[2] / "web"


def fits(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), page.url
    assert page.locator("nav").evaluate_all("items => items.every(n => n.scrollWidth <= n.clientWidth)"), page.url


def exercise(page):
    api = Coordinator("http://127.0.0.1:8765", product=True)
    api.main["capabilities"]["business"] = True
    errors = api.errors
    runs, jobs = [], []

    def snapshot():
        return dict(repo=dict(name="Tienda Sur", file="support.py", line=16),
                    runs=runs, active=None)

    def mock(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(api.origin + "/"):
            errors.append("External request")
            return route.abort()
        if req.method == "GET" and path in STATIC:
            if path == "/favicon.ico":
                return route.fulfill(status=204)
            asset = WEB / ("index.html" if path == "/" else path[1:])
            return route.fulfill(body=asset.read_bytes(), content_type=mimetypes.guess_type(asset)[0])
        if req.method == "GET" and path == "/api/product/distribution":
            return route.fulfill(json={"measurement": None})
        if req.method == "GET" and path == "/red/api/state":
            return route.fulfill(json=snapshot())
        if req.method == "POST" and path in ("/api/stop", "/red/api/start"):
            assert req.headers["x-nexo"] == "1"
            assert req.headers["content-type"].startswith("application/json")
            job = req.post_data_json
            if path == "/api/stop":
                assert job == {}
                api.main.update(status="stopped")
                return route.fulfill(json=api.main)
            assert set(job) == {"mode", "rounds"}
            assert job["mode"] in ("community", "private", "federated")
            rounds = job["rounds"]
            assert type(rounds) is int and 1 <= rounds <= 12
            jobs.append(job)
            work = dict(**job, id=str(len(jobs))*32, started=len(jobs), seconds=1,
                        status="running", round=rounds,
                        nodes=[dict(name=name, round=rounds, samples=count)
                               for name, count in zip(("Tienda Sur", "Casa Río", "Punto Norte"),
                                                      (54, 53, 53))],
                        history=[dict(round=0, correct=13, total=40),
                                 dict(round=rounds, correct=37, total=40,
                                      over_threshold=33, wrong_over_threshold=2)])
            route.fulfill(json=dict(snapshot(), active=work))
            runs.insert(0, dict(work, status="completed"))
            return
        return api.handle(route)

    # Exercise the copy button without reading or changing the system clipboard.
    page.add_init_script("""Object.defineProperty(navigator, 'clipboard', {
        value: {writeText: async text => {window.copiedInvite = text}}
    })""")
    page.route("**/*", mock)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(api.origin)
    expect(page.locator("#home-start")).to_be_visible()
    expect(page.locator("#configure")).to_be_enabled()
    fits(page)

    # Contributing never starts a run or asks for a dashboard token.
    page.locator("#home-contribute").click()
    modal = page.locator("#contribute")
    expect(modal).to_be_visible()
    expect(modal).to_contain_text("Nexo Nodo")
    modal.locator("summary").click()
    expect(modal).to_contain_text("Aportar a Nexo.command")
    modal.locator("#ask-invite").click()
    expect(modal.locator("#invite-copy")).to_contain_text("Copiado")
    assert "por privado" in page.evaluate("window.copiedInvite")
    assert modal.evaluate("d => d.scrollWidth <= d.clientWidth")
    modal.get_by_role("button", name="Cerrar").click()
    expect(modal).to_be_hidden()
    assert not jobs and not api.posts

    # Home goes straight to Cluster without requiring a repository or a scan.
    page.locator("#home-start").click()
    expect(page.locator("#entrenamiento")).to_be_visible()
    expect(page.locator("#scan-submit")).to_be_hidden()
    page.locator("#configure").click()
    page.locator("#rounds").fill("2")
    page.locator("#confirm").click()
    expect(page.locator("#status.training")).to_be_visible()
    assert api.posts == [("/api/start", {"rounds": 2})]
    page.locator("#configure").click()
    page.locator("#confirm").click()
    expect(page.locator("#status.stopped")).to_be_visible()

    # The sample still links to the shared panel in this same tab.
    page.goto(api.origin + "/#producto")
    page.locator("#scan-submit").click()
    page.locator("[data-community-example]").click()
    expect(page.locator("#community-workspace")).to_be_visible()
    assert len(page.context.pages) == 1
    page.locator("#community-contribute").click()
    expect(modal).to_be_visible()
    assert not modal.locator("details").evaluate("d => d.open")
    page.keyboard.press("Escape")
    expect(modal).to_be_hidden()
    rounds = page.locator("#community-rounds")
    start = page.locator("#community-start")
    rounds.fill("13")
    expect(start).to_be_disabled()
    assert not jobs
    for mode, count, title in (("community", 3, "Node 1"), ("private", 1, "Team 1"),
                               ("federated", 12, "Tienda Sur")):
        page.locator(f'input[name="community-mode"][value="{mode}"]').check()
        rounds.fill(str(count))
        expect(start).to_be_enabled()
        start.click()
        expect(page.locator("#community-status")).to_have_text("Training")
        expect(rounds).to_be_disabled()
        expect(page.locator("#community-status")).to_have_text("Complete")
        assert jobs[-1] == {"mode": mode, "rounds": count}
        expect(page.locator("#community-nodes")).to_contain_text(title)
        expect(page.locator("#community-score")).to_have_text("37 / 40")
        expect(page.locator("#community-outcome")).to_contain_text("33 of 40")
        for file in ("patch", "adapter", "report"):
            href = f'/red/api/runs/{runs[0]["id"]}/{file}'
            expect(page.locator("#community-" + file)).to_have_attribute("href", href)
        fits(page)
    assert len(jobs) == 3
    page.locator("#community-history").select_option(runs[-1]["id"])
    expect(rounds).to_have_value("3")
    expect(page.locator('input[name="community-mode"][value="community"]')).to_be_checked()
    assert not errors, errors
    print(f"PASS · {page.viewport_size['width']}px · Contribute, Cluster, Repository, 3 training modes")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=chromium_path())
        try:
            for width in (1320, 390, 320):
                page = browser.new_page(service_workers="block", reduced_motion="reduce",
                                        viewport={"width": width, "height": 840})
                page.set_default_timeout(6500)
                try:
                    exercise(page)
                finally:
                    page.close()
        finally:
            browser.close()
