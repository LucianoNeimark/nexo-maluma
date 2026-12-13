"""Explicit opt-in smoke test using Playwright, a local panel, MLX and the bundled sample."""
import argparse
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from browser import chromium_path


def check(page, origin, captures, expect_forecasts=False):
    def capture(name):
        if captures:
            captures.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=captures / f"{name}.png", full_page=True)

    page.goto(origin + "/#producto", wait_until="networkidle")
    expect(page.locator("#flow")).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 850})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    capture("mobile")
    page.set_viewport_size({"width": 1280, "height": 850})
    capture("source")
    page.locator("#scan-submit").click()
    expect(page.locator(".call").first).to_contain_text("gpt-4o-mini")
    capture("detected")
    page.locator("[data-candidate]").first.click()
    page.locator("#estimate summary").click()
    page.locator("#telemetry-demo").click()
    page.locator("#metrics-consent").check()
    page.get_by_role("button", name="Calculate net savings").click()
    expect(page.locator("#estimate-results")).to_contain_text("49.89")  # 77.65 × .9 minus 20, rounded for display
    page.locator("#estimate summary").click()
    expect(page.locator("#flow-play")).to_be_enabled(timeout=25000)
    expect(page.locator("#engine")).to_have_value("auto")
    expect(page.locator("#strategy-title")).to_contain_text("Data parallel")
    page.locator("#strategy summary").click()
    expect(page.locator("#strategy-sim")).to_contain_text("If a node leaves")
    capture("plan")
    with page.expect_response(lambda r: r.url.endswith("/api/product/play")) as response:
        page.locator("#flow-play").click()
    assert response.value.ok, response.value.text()
    body = response.value.request.post_data_json
    assert len(body["task_id"]) == 32 and body["rounds"] == 8
    capture("training")
    forecast = page.locator("#strategy-forecast")
    if expect_forecasts:
        expect(forecast).to_contain_text("correct on validation", timeout=60000)
        expect(forecast).to_be_visible()
        capture("forecast")
    expect(page.locator("#validate")).to_be_enabled(timeout=180000)
    if expect_forecasts:
        expect(forecast).to_contain_text("Mean absolute error over 7 forecasts", timeout=15000)
        expect(forecast).to_contain_text("recent pace")
    capture("trained")
    with page.expect_response(lambda r: r.url.endswith("/product/evaluate"), timeout=120000) as evaluation:
        page.locator("#validate").click()
    assert evaluation.value.ok, evaluation.value.text()[:200]
    report = evaluation.value.json()
    expect(page.locator("#gate")).to_be_visible()
    capture("validation")
    page.locator("#review-change").click()
    page.locator("#shadow").click()
    expect(page.locator("#mode-live")).to_contain_text("Shadow")
    if report["passed"]:
        page.locator("#rollout").press("End")
        page.locator("#activate").click()
        expect(page.locator("#mode-live")).to_contain_text("100%")
    else:
        expect(page.locator("#activate")).to_be_disabled()
    page.locator("#resolve button").click()
    expect(page.locator("#resolve-result")).to_contain_text("ms")
    capture("rollout")
    page.locator("#rollback").click()
    expect(page.locator("#mode-live")).to_contain_text("Original provider")
    page.locator("#resolve button").click()
    expect(page.locator("#resolve-result")).to_contain_text("Original")
    print("PASS", report["engine"], "passed", report["passed"], "correct",
          {k: m["correct"] for k, m in report["metrics"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--captures", type=Path)
    p.add_argument("--expect-forecasts", action="store_true",
                   help="Require two matching eight-round Play runs in this results directory.")
    args = p.parse_args()
    url = urlsplit(args.url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or url.path or not url.port:
        p.error("Indicá http://127.0.0.1:puerto en un entorno de ensayo.")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium_path(), headless=True)
        page = browser.new_page(service_workers="block")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(args.url + "/") else route.abort())
        try:
            check(page, args.url, args.captures, args.expect_forecasts)
            assert not errors, errors
        except Exception:
            if args.captures:
                args.captures.mkdir(exist_ok=True, parents=True)
                page.screenshot(path=args.captures / "failure.png", full_page=True)
            raise
        finally:
            browser.close()
