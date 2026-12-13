"""Offline location checks. Run with .venv/bin/python tests/product/map.py."""

from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from browser import Coordinator, STATIC, chromium_path

WEB = Path(__file__).resolve().parents[2] / "web"
ZONE = dict(source="timezone", name="Tokyo", country="JP", lat=35.68, lon=139.69)
MOCK = """
window.geoCalls = 0
window.access = {state: 'prompt'}
Object.defineProperty(navigator, 'permissions', {value:{query: async () => access}})
Object.defineProperty(navigator, 'geolocation', {value:{getCurrentPosition(success, error) {
  ++window.geoCalls
  if(access.state === 'denied') error({code:1})
  else success({coords:{latitude:-34.60781, longitude:-58.39072}})
}}})
document.addEventListener('locations', event=>{window.markers=event.detail}, true)
"""


def scenario(browser, permission, local, host="http://127.0.0.1:8876"):
    api = Coordinator(host, product=True)
    api.main["mode"] = "vpn"
    api.main["workers"][0].update(location=ZONE, local=local)
    api.main["workers"].extend([
        dict(id="2", name="Far", status="ready", local=False,
             location=dict(source="device", name="Device area", country="", lat=36, lon=139.7)),
        dict(id="3", name="Near", status="ready", local=False,
             location=dict(source="device", name="Device area", country="", lat=35.9, lon=139.7)),
        dict(id="4", name="Unknown", status="ready", local=False, location=None),
    ])

    def serve(route):
        # Every static file and API response is local or synthetic.
        url = urlsplit(route.request.url)
        if (route.request.method == "GET" and url.path in STATIC and
                f"{url.scheme}://{url.netloc}" == host and not url.query):
            return route.fulfill(path=WEB / (url.path[1:] or "index.html"))
        if url.query or url.path in STATIC:
            api.errors.append(route.request.url)
            return route.abort()
        return api.handle(route)

    page = browser.new_page(service_workers="block", viewport={"width": 340, "height": 736},
                            timezone_id="Pacific/Auckland", reduced_motion="reduce")
    page.route("**/*", serve)
    page.on("pageerror", lambda error: api.errors.append(str(error)))
    page.add_init_script(MOCK + f"\naccess.state = '{permission}'")
    page.goto(host)
    row = page.locator('[data-node="1"]')
    device = page.get_by_role("button", name="Use device location")
    expect(page.locator('[data-node="2"]')).to_contain_text("Device area")
    expect(page.locator('[data-node="3"]')).to_contain_text("Near Tokyo, Japan")
    expect(page.locator('[data-node="4"]')).to_contain_text("Elegir ubicación")
    eligible = local and host.startswith("http://127.")
    if not eligible or permission != "granted":
        expect(row).to_contain_text("Tokyo, Japan")
        expect(row).to_contain_text("Time zone estimate")
        expect(page.locator("#map-caption")).to_contain_text("Time zone estimate")
        assert page.evaluate("geoCalls") == 0
        row.locator("[data-place=set]").click()
        if not eligible:
            expect(device).to_be_hidden()
        else:
            device.click()
            if permission == "denied":
                expect(page.locator("#places-device")).to_contain_text("Location access denied")
                expect(row).to_contain_text("Time zone estimate")

    if eligible and permission != "denied":
        expect(row).to_contain_text("Near Buenos Aires, Argentina")
        expect(row).to_contain_text("Approximate device location")
        assert page.evaluate("geoCalls") == 1
        assert page.evaluate("[markers[0].lat,markers[0].lon]") == [-34.6, -58.4]
        assert page.evaluate("sessionStorage.length") == 0
        row.locator("[data-place=set]").click()
        page.locator("#places-search").fill("Córdoba")
        page.locator("#places-search").press("Enter")
        expect(row).to_contain_text("Córdoba, Argentina")
        assert "58.39072" not in page.evaluate("JSON.stringify(sessionStorage)")
        row.locator("[data-place=set]").click()
        page.locator("#places-remove").click()
        expect(row).to_contain_text("Near Buenos Aires")
        page.evaluate("access.state='denied'; access.onchange()")
        expect(row).to_contain_text("Time zone estimate")
        expect(page.locator("#map-caption")).to_contain_text("Time zone estimate")
    if permission == "granted" and eligible:
        row.locator("[data-place=set]").click()
        page.locator("#places-search").fill("Rosario")
        page.locator("#places-search").press("Enter")
        page.reload()
        expect(row).to_contain_text("Rosario, Argentina")
        assert page.evaluate("geoCalls") == 0
        row.locator("[data-place=set]").click()
        page.locator("#places-remove").click()
        expect(row).to_contain_text("Near Buenos Aires")
        assert page.evaluate("geoCalls") == 1
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not api.posts and not api.errors, (api.posts, api.errors)
    page.close()


if __name__ == "__main__":
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(headless=True, executable_path=chromium_path())
        for status in ["prompt", "granted", "denied"]:
            scenario(chromium, status, local=True)
        scenario(chromium, "granted", local=False)
        scenario(chromium, "granted", local=True, host="https://example.invalid")
        chromium.close()
        print("PASS local permission, remote isolation, distance, overrides and revocation")
