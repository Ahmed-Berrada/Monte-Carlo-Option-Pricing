"""The browser engine: the same core, held to the Python engine and to its own native build.

Three layers. The native build of kernels/web.cpp must give the numbers of `price`, `price_american`, `risk_grid`
and `sample_paths` on the same seeds. The WebAssembly build must give the numbers of the native build. And the
examples must give the prices recorded on the GPU.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")

from mcpricer import price, price_american, risk_grid  # noqa: E402
from mcpricer.american import American  # noqa: E402
from mcpricer.engine.compile import CompilerNotFound, web_library  # noqa: E402
from mcpricer.paths import sample_paths  # noqa: E402
from mcpricer.reference import reference_price  # noqa: E402
from mcpricer.service.schema import PriceRequest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "mcpricer" / "webui"
PRESETS = json.loads((WEB / "presets.json").read_text(encoding="utf-8"))
DEFAULT = PRESETS["default"]
SAME = 1e-9
"""Largest relative gap allowed between two builds. The random integers are identical; log, exp, cos and erfc come
from different maths libraries, whose last bits differ, and the sums are added in a different order."""


def merged(**groups) -> dict:
    return {name: {**DEFAULT[name], **groups.get(name, {})} for name in ("product", "model", "settings")}


def text(ticket: dict, **extra) -> str:
    lines = [f"{g}.{k}={str(v).lower() if isinstance(v, bool) else v}" for g, f in ticket.items() for k, v in f.items()]
    return "\n".join([*lines, *(f"{k.replace('__', '.')}={v}" for k, v in {"limits__work": 1e10, **extra}.items())])


def native(ticket_text: str) -> dict:
    lib = web_library()
    problem = lib.web_start(ticket_text.encode()).decode()
    if problem:
        return {"problem": problem}
    while lib.web_advance() < 1:
        pass
    answer = {"price": json.loads(lib.web_result())}
    answer["paths"] = json.loads(lib.web_paths(ticket_text.encode(), 5))
    return answer


def wasm(tickets: list[str]) -> list[dict]:
    body = json.dumps([{"ticket": t, "paths": 5} for t in tickets])
    done = subprocess.run(["node", str(ROOT / "tests" / "web_engine.mjs")], input=body, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def python_side(ticket: dict):
    """The product, the model and the settings the HTTP API builds from the same ticket."""

    def numbers(value) -> list[float]:
        return [float(x) for x in str(value).split(",")]

    model = {**ticket["model"], "spot": numbers(ticket["model"]["spot"]), "vol": numbers(ticket["model"]["vol"])}
    request = PriceRequest(product=ticket["product"], model=model, settings=ticket["settings"])
    model = request.model.build()
    return request.product.build(model.n_assets), model, request.settings


THREE = {"spot": "100, 80, 120", "vol": "0.25, 0.30, 0.20", "correlation": 0.4}
SMALL = {"paths": 20_000}
CASES = {
    "european call": merged(settings=SMALL),
    "european put, large seed": merged(product={"kind": "put", "strike": 110}, settings={**SMALL, "seed": 2**52 + 7}),
    "antithetic": merged(settings={**SMALL, "antithetic": True}),
    "digital": merged(product={"type": "digital", "cash": 10}, settings=SMALL),
    "up-and-out": merged(product={"type": "barrier", "strike": 95, "rebate": 1}, settings=SMALL),
    "down-and-in put": merged(
        product={"type": "barrier", "kind": "put", "barrier": 85, "direction": "down-and-in"}, settings=SMALL
    ),
    "barrier watched monthly": merged(product={"type": "barrier", "monitoring": 12}, settings=SMALL),
    "asian": merged(product={"type": "asian"}, settings=SMALL),
    "geometric asian": merged(product={"type": "asian", "average": "geometric"}, settings=SMALL),
    "lookback": merged(product={"type": "lookback"}, settings=SMALL),
    "fixed-strike lookback put": merged(
        product={"type": "lookback", "floating": False, "kind": "put", "strike": 105}, settings=SMALL
    ),
    "worst-of autocall": merged(
        product={"type": "autocall", "underlying": "worst", "maturity": 3, "first_call": 4}, model=THREE, settings=SMALL
    ),
    "autocall watched daily": merged(
        product={"type": "autocall", "underlying": "single", "ki_monitoring": "continuous", "memory": False},
        settings={"paths": 4000},
    ),
    "basket": merged(product={"underlying": "basket", "strike": 1}, model=THREE, settings=SMALL),
    "best-of barrier": merged(
        product={"type": "barrier", "underlying": "best", "strike": 1, "barrier": 1.4},
        model=THREE,
        settings={"paths": 2000},
    ),
    "heston": merged(model={"type": "heston"}, product={"kind": "put", "strike": 90}, settings={"paths": 10_000}),
    "heston on two assets": merged(
        model={"type": "heston", "spot": "100, 50"},
        product={"underlying": "worst", "strike": 1},
        settings={"paths": 4000},
    ),
}


def native_ready() -> bool:
    try:
        web_library()
        return True
    except CompilerNotFound:
        return False


def wasm_ready() -> bool:
    return (WEB / "engine" / "engine.wasm").exists() and shutil.which("node") is not None


needs_native = pytest.mark.skipif(not native_ready(), reason="no host C++ compiler")
needs_wasm = pytest.mark.skipif(
    not wasm_ready() and not os.environ.get("MCPRICER_REQUIRE_WASM"), reason="python tools/build_web.py has not run"
)


def close(a, b, tolerance: float = SAME, scale: float = 1.0) -> None:
    assert abs(a - b) <= tolerance * max(scale, abs(b)), (a, b)


def agree(a, b, where: str = "") -> None:
    """Two JSON answers with the same shape and the same numbers, to SAME."""
    if isinstance(b, dict):
        assert a.keys() == b.keys(), where
        for key in b:
            agree(a[key], b[key], f"{where}.{key}")
    elif isinstance(b, list):
        assert len(a) == len(b), where
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            agree(x, y, f"{where}[{k}]")
    elif isinstance(b, (int, float)) and not isinstance(b, bool) and a is not None:
        # An error that is exactly zero in one sum is the square root of a rounding in the other.
        floor = 1e-7 if where.endswith(("std_error", "half_width")) else SAME
        assert abs(a - b) <= max(floor, SAME * abs(b)), (where, a, b)
    else:
        assert a == b, where


@needs_native
@pytest.mark.parametrize("name", CASES)
def test_native_build_gives_the_python_engine_numbers(name):
    ticket = CASES[name]
    product, model, settings = python_side(ticket)
    s = {"paths": settings.paths, "seed": settings.seed, "antithetic": settings.antithetic, "device": "cpu"}
    expected = price(product, model, greeks=True, **s)
    answer = native(text(ticket))["price"]

    close(answer["price"], expected.price)
    close(answer["std_error"], expected.std_error)
    assert answer["paths"] == expected.paths and answer["meta"]["steps"] == expected.meta["steps"]
    assert answer["meta"]["barrier_bridge"] == expected.meta["barrier_bridge"]
    for key, value in expected.diagnostics.items():
        np.testing.assert_allclose(answer["diagnostics"][key], value, atol=1e-12)
    greeks, got = expected.greeks, answer["greeks"]
    for mine, theirs in (*zip(got["delta"], greeks.delta, strict=True), (got["vega"], greeks.vega),
                         (got["rho"], greeks.rho), *zip(got["gamma"], greeks.gamma, strict=True)):  # fmt: skip
        close(mine["value"], theirs.value, 1e-8)
        close(mine["std_error"], theirs.std_error, 1e-6)

    reference = reference_price(product, model)
    assert (answer["reference"] is None) == (reference is None)
    if reference:
        close(answer["reference"]["value"], reference.value)
        assert answer["reference"]["method"] == reference.method

    drawn, sample = native(text(ticket))["paths"], sample_paths(product, model, 5, settings.seed)
    if len(sample.times) <= 400:
        np.testing.assert_allclose(drawn["times"], sample.times, rtol=1e-5)
        np.testing.assert_allclose(drawn["levels"], sample.levels, rtol=1e-5)


@needs_native
def test_native_american_gives_the_python_numbers():
    ticket = merged(
        product={"type": "american", "kind": "put", "exercise": 25}, settings={"greeks": False, "paths": 20_000}
    )
    product, model, settings = python_side(ticket)
    assert isinstance(product, American)
    expected = price_american(product, model, paths=settings.paths, seed=settings.seed, device="cpu")
    answer = native(text(ticket))["price"]
    # The rule comes from a regression solved by two different routines: a path at the edge of the rule may be
    # exercised by one and not by the other.
    close(answer["price"], expected.price, 0.01 * expected.std_error)
    close(answer["std_error"], expected.std_error, 1e-3)
    reference = reference_price(product, model)
    close(answer["reference"]["value"], reference.value)
    assert answer["reference"]["bound"] == "lower" and abs(answer["reference"]["z"]) < 4


@needs_native
def test_native_risk_grid_gives_the_python_numbers():
    ticket = merged(settings={"paths": 20_000, "greeks": False})
    product, model, settings = python_side(ticket)
    spots, vols = [-0.1, 0, 0.2], [0.05, 0, -0.05]
    expected = risk_grid(product, model, spots, vols, paths=settings.paths, seed=settings.seed, device="cpu")
    grid = native(text(ticket, grid__spot_moves="-0.1,0,0.2", grid__vol_moves="0.05,0,-0.05"))["price"]["grid"]
    np.testing.assert_allclose(grid["price"], expected.price, rtol=SAME)
    np.testing.assert_allclose(grid["pnl"], expected.pnl, atol=1e-8)
    np.testing.assert_allclose(grid["pnl_error"], expected.pnl_error, atol=1e-8)


REFERENCE_CASES = [
    merged(product={"type": "barrier", "kind": kind, "direction": direction, "strike": strike, "barrier": level,
                    "rebate": 2})
    for kind in ("call", "put")
    for direction, level in (("up-and-out", 115), ("up-and-in", 115), ("down-and-out", 90), ("down-and-in", 90))
    for strike in (85, 100, 120)
] + [
    merged(product={"type": "lookback", "kind": kind, "floating": floating, "strike": strike},
           model={"rate": rate, "dividend": 0.02})
    for kind in ("call", "put") for floating in (True, False) for strike in (90, 110) for rate in (0.05, 0.0)
] + [
    merged(product={"kind": kind, "strike": strike, "maturity": t}, model={"type": "heston"})
    for kind in ("call", "put") for strike in (70, 100, 140) for t in (0.25, 5)
]  # fmt: skip


@needs_native
def test_every_closed_form_matches_its_python_original():
    for ticket in REFERENCE_CASES:
        ticket["settings"] = {**ticket["settings"], "paths": 1000, "greeks": False}
        product, model, _ = python_side(ticket)
        close(native(text(ticket))["price"]["reference"]["value"], reference_price(product, model).value)


BAD = [
    ({"product": {"strike": ""}}, "Strike is empty: enter a number."),
    ({"product": {"strike": "abc"}}, 'Strike: "abc" is not a number.'),
    ({"product": {"strike": "nan"}}, "is not a number"),
    ({"product": {"strike": -5}}, "Strike must be above 0"),
    ({"product": {"maturity": 0}}, "Maturity, in years, must be above 0 and at most 30; it is 0."),
    ({"model": {"vol": "20"}}, "Volatility (0.2 is 20 %) must be above 0.001 and at most 3; it is 20."),
    ({"model": {"spot": "0"}}, "Spot must be above 0"),
    ({"model": {"rate": 3}}, "Rate (0.03 is 3 %) must be between -0.2 and 0.5; it is 3."),
    ({"model": {"dividend": "x"}}, "Dividend yield"),
    ({"model": {"vol": "0.005"}}, "too low to be moved down"),
    ({"settings": {"seed": "1.5"}}, "Seed must be a whole number"),
    ({"settings": {"seed": -1}}, "Seed must be a whole number"),
    ({"settings": {"paths": 10}}, "Paths must be between 1000"),
    ({"product": {"type": "asian", "observations": 2.5}}, "must be a whole number"),
    ({"product": {"underlying": "worst", "strike": 100}, "model": {"spot": "1,2"}}, "a strike of 1 is at the money"),
    ({"product": {"underlying": "worst", "strike": 1}, "model": {"spot": "1,2,3", "vol": "0.2,0.3"}}, "3 spots and 2"),
    ({"product": {"underlying": "worst", "strike": 1}, "model": {"spot": "1,2,3", "correlation": -0.6}}, "possible"),
    ({"product": {"type": "autocall", "underlying": "worst", "first_call": 13}}, "cannot come after"),
    ({"product": {"type": "american"}}, "without Greeks"),
    ({"model": {"type": "local_vol"}}, "not available in the browser"),
]  # fmt: skip


@needs_native
@pytest.mark.parametrize(("groups", "fragment"), BAD)
def test_bad_tickets_are_refused_in_words(groups, fragment):
    assert fragment in native(text(merged(**groups)))["problem"]


@needs_native
def test_a_run_too_long_is_refused_or_fitted():
    ticket = merged(settings={"paths": 1 << 20})
    assert "at most 142857 paths" in native(text(ticket, limits__work=1e6))["problem"]
    assert native(text(ticket, limits__work=1e6, limits__fit=1))["price"]["paths"] == 1 << 17


@needs_wasm
def test_webassembly_gives_the_native_numbers():
    american = merged(product={"type": "american", "kind": "put"}, settings={"greeks": False, "paths": 20_000})
    tickets = [text(t) for t in CASES.values()]
    tickets += [text(merged(settings=SMALL), grid__spot_moves="-0.1,0,0.2", grid__vol_moves="0.05,0,-0.05")]
    answers = wasm([*tickets, text(american), *(text(merged(**groups)) for groups, _ in BAD)])
    for ticket, answer in zip(tickets, answers, strict=False):
        agree(answer, native(ticket))
    ours, theirs = answers[len(tickets)]["price"], native(text(american))["price"]
    close(ours["price"], theirs["price"], 0.01 * theirs["std_error"])
    for (_, fragment), answer in zip(BAD, answers[len(tickets) + 1 :], strict=True):
        assert fragment in answer["problem"]


@needs_wasm
def test_webassembly_european_price_against_black_scholes():
    """Over 100 seeds, the 95 % interval must hold the Black-Scholes price about 95 times (4 binomial sigmas)."""
    tickets = [text(merged(settings={"paths": 20_000, "seed": s, "greeks": False})) for s in range(100)]
    answers = [a["price"] for a in wasm(tickets)]
    assert all(a["reference"]["method"] == "Black-Scholes" for a in answers)
    assert 86 <= sum(a["reference"]["inside"] for a in answers) <= 100
    assert all(abs(a["reference"]["z"]) < 4 for a in answers)


@needs_wasm
def test_webassembly_gives_the_prices_recorded_on_the_gpu():
    recorded = json.loads((WEB / "demo" / "gpu.json").read_text(encoding="utf-8"))
    presets = {p["id"]: p["ticket"] for p in PRESETS["presets"] if not p.get("recorded")}
    tickets = [text(merged(**{**t, "settings": {**t.get("settings", {}), "greeks": False}})) for t in presets.values()]
    for name, answer in zip(presets, wasm(tickets), strict=True):
        assert answer["price"]["paths"] == recorded[name]["paths"]
        assert answer["price"]["price"] == pytest.approx(recorded[name]["price"], rel=1e-5), name
