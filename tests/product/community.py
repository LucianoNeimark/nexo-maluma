"""Browser regression for the two Nexo roles. All requests are intercepted locally."""
from pathlib import Path
from urllib.parse import urlsplit
import mimetypes
import sys

from playwright.sync_api import expect, sync_playwright

from browser import Coordinator, STATIC, chromium_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from empresas import red


def exercise(page):
    api = Coordinator("http://127.0.0.1:8765", product=True)
    api.main["capabilities"]["business"] = True
    errors = api.errors
    runs = []

    def snapshot():
        return dict(repo=dict(name="Tienda Sur", file="support.py", line=16),
                    accounts=list(red.accounts(runs).values()), runs=runs, active=None)

    def mock(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(api.origin + "/"):
            errors.append("External request")
            return route.abort()
        if req.method == "GET" and path in STATIC:
            if path == "/favicon.ico":
                return route.fulfill(status=204)
            asset = ROOT / "web" / ("index.html" if path == "/" else path[1:])
            return route.fulfill(body=asset.read_bytes(), content_type=mimetypes.guess_type(asset)[0])
        if req.method == "GET" and path == "/red/api/state":
            return route.fulfill(json=snapshot())
        if req.method == "POST" and path == "/red/api/start":
            assert req.headers["x-nexo"] == "1"
            job = req.post_data_json
            sponsor, rounds = job["sponsor"], job["rounds"]
            assert job == dict(mode="community", sponsor=sponsor, rounds=rounds, budget=3*rounds)
            work = dict(**job, id=str(len(runs)+1)*32, started=len(runs)+1,
                        seconds=1, credits=job["budget"], status="running", round=rounds,
                        nodes=[dict(credits=rounds, account=a, round=rounds) for a in red.providers(sponsor)],
                        history=[dict(round=0,correct=2,total=4),dict(round=rounds,correct=3,total=4)])
            response = dict(snapshot(), active=work)
            runs.insert(0,dict(work,status="completed"))
            return route.fulfill(json=response)
        return api.handle(route)

    page.route("**/*",mock)
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.goto(api.origin)
    for width in (320,390,870,1320):
        page.set_viewport_size({"width":width,"height":840})
        expect(page.locator("#community-link")).to_be_visible()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.locator('nav').evaluate('n => n.scrollWidth <= n.clientWidth')
    page.locator("#home-start").click()
    page.locator("#scan-submit").click()
    page.locator("[data-community-example]").click()
    expect(page.locator("#community-workspace")).to_be_visible()
    assert len(page.context.pages) == 1
    page.locator("#community-rounds").fill("3")
    page.locator("#community-start").click()
    expect(page.locator("#community-status")).to_have_text("Complete")
    expect(page.locator("#community-patch")).to_have_attribute("href",f'/red/api/runs/{runs[0]["id"]}/patch')
    page.locator(".brand").click()
    page.locator("#home-contribute").click()
    expect(page.locator("#community-transfers")).to_contain_text("Project paid 9 credits")
    for width in (320,390,910,1300):
        page.set_viewport_size({"width":width,"height":860})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.locator('[data-use="node2"]').click()
    expect(page.locator("#community-sponsor")).to_have_value("node2")
    expect(page.locator("#community-rounds")).to_have_value("1")
    page.locator("#community-start").click()
    expect(page.locator("#community-status")).to_have_text("Complete")
    page.locator("#community-contribute").click()
    expect(page.locator('[data-use="node2"]')).to_be_disabled()
    assert [a["balance"] for a in snapshot()["accounts"]] == [112,4,0,4]
    assert not errors, errors
    print("PASS · Repository → Community → Contribute → Use credits")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=chromium_path())
        try:
            page = browser.new_page(service_workers="block")
            page.set_default_timeout(6500)
            exercise(page)
        finally:
            browser.close()
