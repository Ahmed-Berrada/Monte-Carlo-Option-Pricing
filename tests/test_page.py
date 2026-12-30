"""The live page in a real browser, served as GitHub Pages serves it: static files, no API, no special headers.

Needs the WebAssembly build (python tools/build_web.py) and `pip install playwright`.
"""

import functools
import os
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mcpricer.analytic import european_price

WEB = Path(__file__).resolve().parent.parent / "mcpricer" / "webui"
if os.environ.get("MCPRICER_REQUIRE_WASM") is None:
    pytest.importorskip("playwright")
    if not (WEB / "engine" / "engine.wasm").exists():
        pytest.skip("python tools/build_web.py has not run", allow_module_level=True)
sync = pytest.importorskip("playwright.sync_api")
SIZES = {"desktop": {"width": 1440, "height": 900}, "phone": {"width": 428, "height": 926}}
GRID_DONE = "document.querySelector('#grid-caption').textContent.includes('in this browser')"
FRAME = "new Promise(r => { const t = performance.now(); requestAnimationFrame(() => r(performance.now() - t)); })"
MARK = "document.querySelector('#readout').firstElementChild.dataset.old = '1'"
FRESH = "!document.querySelector('#readout [data-old]') && document.querySelector('#result').ariaBusy === 'false'"
"""The readout has been written again since MARK, and the run behind it is over."""


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@pytest.fixture(scope="module")
def address():
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=WEB))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync.sync_playwright() as p:
        chromium = p.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture(params=SIZES)
def page(request, browser, address):
    phone = request.param == "phone"
    context = browser.new_context(viewport=SIZES[request.param], has_touch=phone, is_mobile=phone)
    page = context.new_page()
    page.problems = []
    page.on("console", lambda m: page.problems.append(m.text) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    page.on("response", lambda r: page.problems.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    # The fonts come from another host: the page must stand without them, and the test must not depend on them.
    page.route(re.compile("fonts.googleapis.com"), lambda r: r.fulfill(content_type="text/css", body=""))
    page.goto(address)
    settled(page)
    yield page
    assert page.problems == []
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    context.close()


def settled(page) -> None:
    page.wait_for_selector("#result[aria-busy=false]", timeout=60_000)


def shown(page) -> tuple[float, float]:
    """The price and its margin of error on the page."""
    price, margin = page.inner_text("#readout .price").replace(",", "").split("±")
    return float(price), float(margin)


def edit(page, field: str, value: str) -> None:
    """Types a value as a visitor would, and waits for the price that follows."""
    page.evaluate(MARK)
    if page.locator(field).evaluate("e => e.tagName") == "SELECT":
        page.select_option(field, value)
    else:
        page.fill(field, value)
        page.press(field, "Tab")
    page.wait_for_function(FRESH, timeout=60_000)


def test_every_input_moves_the_price_and_it_agrees_with_black_scholes(page):
    market = {"spot": 100, "strike": 100, "maturity": 1, "rate": 0.03, "dividend": 0.01, "vol": 0.2}
    edits = [
        ("#product-strike", "strike", "110"),
        ("#product-maturity", "maturity", "2"),
        ("#model-spot", "spot", "105"),
        ("#model-vol", "vol", "0,3"),
        ("#model-rate", "rate", "4%"),
        ("#model-dividend", "dividend", "0.02"),
    ]
    for field, name, value in edits:
        edit(page, field, value)
        market[name] = float(value.strip("%").replace(",", ".")) / (100 if "%" in value else 1)
        price, margin = shown(page)
        # Two margins are four standard errors; the page shows the margin with two digits.
        assert abs(price - european_price(**market)) < 2.1 * margin, (name, price)
        assert "Black-Scholes gives" in page.inner_text("#readout .verdict")
    before = shown(page)[0]
    edit(page, "#settings-seed", "7")
    assert shown(page)[0] != before
    edit(page, "#settings-paths", "16384")
    assert "16,384 paths" in page.inner_text("#readout")
    edit(page, "#product-kind", "put")
    assert abs(shown(page)[0] - european_price(**market, kind="put")) < 2.1 * shown(page)[1]


def test_the_keyboard_keeps_its_place_after_an_edit(page):
    page.focus("#product-strike")
    edit(page, "#product-strike", "101")
    assert page.evaluate("document.activeElement.id") == "product-maturity"


def test_every_example_prices(page):
    for button in page.locator("#presets button").all():
        page.evaluate(MARK)
        button.click()
        page.wait_for_function(FRESH, timeout=60_000)
        price, margin = shown(page)
        assert price > 0 and margin > 0
        recorded = "recorded" in button.inner_text()
        assert ("Recorded GPU run" in page.inner_text("#readout")) == recorded
        assert ("in this browser" in page.inner_text("#readout")) != recorded
        assert page.locator("#product-maturity").is_editable() != recorded


def test_bad_inputs_are_answered_in_words_and_leave_no_price(page):
    for field, value, message in [
        ("#product-strike", "abc", '"abc" is not a number'),
        ("#product-strike", "", "Strike is empty"),
        ("#product-strike", "-1", "Strike must be above 0"),
    ]:
        edit(page, field, value)
        assert message in page.inner_text("#readout") and message in page.inner_text("#ticket-note")
        assert page.locator("#readout .price").count() == 0
    edit(page, "#product-strike", "100")
    edit(page, "#model-vol", "20")
    assert "at most 3" in page.inner_text("#readout")
    edit(page, "#model-vol", "20%")
    assert shown(page)[0] > 0


def test_a_long_run_shows_its_progress_stays_responsive_and_can_be_cancelled(page):
    page.select_option("#model-type", "heston")
    page.wait_for_selector("#model-kappa")
    page.select_option("#settings-paths", "131072")
    page.wait_for_selector("#run-progress:not([hidden])", timeout=30_000)
    # The page answers while the worker computes: a frame comes back quickly.
    assert (
        page.evaluate(
            "new Promise(r => { const t = performance.now(); requestAnimationFrame(() => r(performance.now() - t)); })"
        )
        < 1000
    )
    # The price settles in front of the visitor instead of arriving at the end.
    page.wait_for_function("document.querySelector('#readout').innerText.includes('in this browser')")
    page.click("#run-progress button")
    page.wait_for_selector("#run-progress", state="hidden")
    assert "Cancelled" in page.inner_text("#ticket-note")
    edit(page, "#settings-paths", "4096")
    assert "4,096 paths" in page.inner_text("#readout")


def test_risk_grid_follows_the_ticket(page):
    page.wait_for_function(
        "document.querySelector('#grid-caption').textContent.includes('in this browser')", timeout=60_000
    )
    edit(page, "#product-strike", "120")
    page.click("#run-grid")
    page.wait_for_function(
        "document.querySelector('#grid-caption').textContent.includes('in this browser')", timeout=60_000
    )
    assert "scenarios on" in page.inner_text("#grid-caption")


def test_an_engine_that_cannot_load_is_reported(browser, address):
    page = browser.new_page()
    page.route(re.compile("engine.wasm|fonts.googleapis.com"), lambda r: r.abort())
    page.goto(address)
    page.wait_for_selector("#result[aria-busy=false]", timeout=60_000)
    assert "it needs WebAssembly" in page.inner_text("#readout")
    page.close()
