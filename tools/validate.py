"""Prices every product family against an independent reference and records the outcome.

    python tools/validate.py            # writes mcpricer/data/validation.json

A row passes when simulation and reference are within THRESHOLD standard errors (of both, when the reference is
itself a simulation), or within the tolerance stated in its verdict when one side has a known bias.
"""

import json
import platform
import sys
from datetime import datetime, timezone
from math import exp, hypot, log, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from reference import autocall_payoffs, bs_paths, mean_and_error  # noqa: E402

from mcpricer import (  # noqa: E402
    American,
    Asian,
    Autocall,
    Barrier,
    BestOf,
    BlackScholes,
    Curve,
    Digital,
    European,
    Heston,
    LocalVol,
    Lookback,
    price,
    price_american,
)  # fmt: skip
from mcpricer import analytic as an  # noqa: E402
from mcpricer.bench import cpu_model  # noqa: E402
from mcpricer.calibration import SAMPLE_MARKET, fit_surface, load_quotes  # noqa: E402
from mcpricer.engine.run import gpu_available  # noqa: E402
from mcpricer.reference import reference_price  # noqa: E402
from mcpricer.surface import dupire_surface  # noqa: E402

THRESHOLD = 3.0
PATHS = {"gpu": 1 << 22, "cpu": 1 << 20}

TERM = BlackScholes(100, Curve((0.5,), (0.25, 0.18)), rate=Curve((0.3,), (0.03, 0.06)), dividend=0.02)
FLAT = BlackScholes(100, 0.25, rate=0.05, dividend=0.02)
TWO = BlackScholes([100, 50], [0.2, 0.3], rate=0.03, dividend=[0.01, 0.0], correlation=0.4)
THREE = BlackScholes([100, 80, 120], [0.25, 0.3, 0.2], rate=0.03, dividend=[0.02, 0.01, 0.03],
                     correlation=[[1, 0.6, 0.5], [0.6, 1, 0.4], [0.5, 0.4, 1]])  # fmt: skip
HESTON = Heston(100, 0.04, 1.5, 0.06, 0.5, -0.7, rate=0.03, dividend=0.01)
BS = "Black-Scholes"
BS_TERM = "Black-Scholes, term structures of rates and volatility"


def row(product, model, reference, device, result, value, z, passed, verdict):
    return {
        "product": product, "model": model, "reference": reference, "device": device, "price": result.price,
        "half_width": result.half_width, "paths": result.paths, "reference_value": value, "z": z, "pass": bool(passed),
        "verdict": verdict,
    }  # fmt: skip


def closed_form(name, model_name, product, model, device, seed, **kwargs):
    ref = reference_price(product, model)
    result = price(product, model, paths=PATHS[device], seed=seed, device=device, **kwargs)
    z = (result.price - ref.value) / result.std_error
    verdict = f"within {THRESHOLD:.0f} standard errors" if abs(z) < THRESHOLD else "outside"
    return row(name, model_name, ref.method, device, result, ref.value, z, abs(z) < THRESHOLD, verdict)


def against_simulation(name, model_name, product, model, device, seed, ref, ref_error, **kwargs):
    result = price(product, model, paths=PATHS[device], seed=seed, device=device, **kwargs)
    z = (result.price - ref) / hypot(result.std_error, ref_error)
    verdict = f"within {THRESHOLD:.0f} standard errors of both" if abs(z) < THRESHOLD else "outside"
    return row(name, model_name, "separate NumPy simulation", device, result, ref, z, abs(z) < THRESHOLD, verdict)


def run(device: str) -> list[dict]:
    rows = []
    rows.append(closed_form("European put", BS_TERM, European(95, 1.0, "put"), TERM, device, 3))
    rows.append(closed_form("Digital put", BS_TERM, Digital(105, 1.0, "put", cash=10), TERM, device, 5))
    rows.append(closed_form("Geometric Asian call, 12 dates", BS_TERM, Asian(100, 1.0, 12, average="geometric"), TERM,
                            device, 6))  # fmt: skip

    times = np.arange(1, 13) / 12
    paths = bs_paths([100], [0.25], 0.05, [0.02], [[1.0]], times, 2_000_000, seed=1)[:, :, 0]
    ref = mean_and_error(exp(-0.05) * np.maximum(paths.mean(axis=1) - 100, 0))
    rows.append(against_simulation("Arithmetic Asian call, 12 dates, control variate", BS, Asian(100, 1.0, 12), FLAT,
                                   device, 8, *ref))  # fmt: skip
    alive = paths.max(axis=1) < 120
    ref = mean_and_error(exp(-0.05) * np.maximum(paths[:, -1] - 95, 0) * alive)
    rows.append(against_simulation("Up-and-out call, watched monthly", BS, Barrier(95, 1.0, 120, "up-and-out",
                                   monitoring=12), FLAT, device, 11, *ref))  # fmt: skip
    del paths

    for direction, kind, strike, level in [("up-and-out", "call", 90, 120), ("down-and-out", "put", 110, 85),
                                           ("up-and-in", "put", 110, 120), ("down-and-in", "call", 90, 85)]:  # fmt: skip
        product = Barrier(strike, 1.0, level, direction, kind, rebate=3.0)
        label = f"{direction.replace('-', ' ').capitalize()} {kind}, watched continuously, with rebate"
        rows.append(closed_form(label, BS, product, FLAT, device, 9))
    rows.append(closed_form("Lookback call, floating strike", BS, Lookback(1.0, "call"), FLAT, device, 12,
                            antithetic=True))  # fmt: skip
    rows.append(closed_form("Lookback put, fixed strike", BS, Lookback(1.0, "put", 105), FLAT, device, 12,
                            antithetic=True))  # fmt: skip

    sigma = sqrt(0.2**2 + 0.3**2 - 2 * 0.4 * 0.2 * 0.3) * sqrt(2.0)
    first = exp(-0.01 * 2.0)
    d1 = (log(first) + 0.5 * sigma**2) / sigma
    exact = 1.0 + first * an.norm_cdf(d1) - an.norm_cdf(d1 - sigma)
    result = price(European(1e-12, 2.0, underlying=BestOf()), TWO, paths=PATHS[device], seed=14, device=device)
    z = (result.price - exact) / result.std_error
    rows.append(row("Best of two assets", "Black-Scholes, two correlated assets", "Margrabe", device, result, exact, z,
                    abs(z) < THRESHOLD, f"within {THRESHOLD:.0f} standard errors" if abs(z) < THRESHOLD else "outside"))  # fmt: skip

    times = np.arange(1, 13) / 4
    paths = bs_paths(THREE.spot, [0.25, 0.3, 0.2], 0.03, [0.02, 0.01, 0.03], THREE.correlation, times, 1_000_000, 4)
    worst = (paths / np.array(THREE.spot)).min(axis=2)
    ref = mean_and_error(autocall_payoffs(worst, times, 0.03, 1.0, 0.7, 0.025, 0.6, 1.0, True, 4))
    note = Autocall(3.0, 12, autocall_barrier=1.0, coupon_barrier=0.7, coupon=0.025, ki_barrier=0.6, first_call=4)
    rows.append(against_simulation("Worst-of autocall with memory, 12 dates", "Black-Scholes, three correlated assets",
                                   note, THREE, device, 16, *ref))  # fmt: skip
    del paths

    for strike, kind in ((100, "call"), (80, "put")):
        rows.append(closed_form(f"European {kind}, strike {strike}", "Heston, 52 steps a year", European(strike, 1.0, kind),
                                HESTON, device, 5, antithetic=True))  # fmt: skip

    market = SAMPLE_MARKET
    surface = fit_surface(load_quotes(), **market)
    local = LocalVol(market["spot"], dupire_surface(surface, market["spot"], market["rate"], market["dividend"]),
                     rate=market["rate"], dividend=market["dividend"])  # fmt: skip
    forward, discount = market["spot"] * exp(market["rate"] - market["dividend"]), exp(-market["rate"])
    for moneyness in (-1.0, 0.0, 1.0):
        strike = forward * exp(moneyness * 0.22)
        kind = "call" if strike >= forward else "put"
        target = float(surface.implied_vol(log(strike / forward), 1.0))
        result = price(European(strike, 1.0, kind), local, paths=PATHS[device], seed=3, device=device,
                       steps_per_year=400, antithetic=True)  # fmt: skip
        value = an.european_price(market["spot"], strike, 1.0, market["rate"], market["dividend"], target, kind)
        gap = an.implied_vol(result.price, forward, strike, 1.0, discount, kind) - target
        rows.append(row(f"European {kind}, strike {strike:.1f}", "Local volatility (Dupire), 400 steps a year",
                        "the surface's own implied volatility", device, result, value,
                        (result.price - value) / result.std_error, abs(gap) < 10e-4,
                        f"{gap * 1e4:+.1f} basis points of volatility (tolerance 10)"))  # fmt: skip

    product = American(100, 1.0, "put", exercise=50)
    ref = reference_price(product, FLAT)
    result = price_american(product, FLAT, paths=min(PATHS[device], 1 << 19), seed=3, device=device)
    gap = (ref.value - result.price) / ref.value
    rows.append(row("American put, 50 exercise dates (Longstaff-Schwartz)", BS, ref.method, device, result, ref.value,
                    (result.price - ref.value) / result.std_error, -0.002 < gap < 0.01,
                    f"lower bound, {gap * 100:.2f}% below the tree (tolerance 1%)"))  # fmt: skip

    call, model = European(105, 1.0), BlackScholes(100, 0.2, rate=0.05, dividend=0.01)
    result = price(call, model, paths=PATHS[device], seed=5, device=device, greeks=True, antithetic=True)
    exact = an.european_greeks(100, 105, 1.0, 0.05, 0.01, 0.2)
    for name, estimate, value in (
        ("Delta", result.greeks.delta[0], exact.delta),
        ("Vega", result.greeks.vega, exact.vega),
    ):
        z = (estimate.value - value) / estimate.std_error
        ok = abs(estimate.value - value) < THRESHOLD * estimate.std_error + 1e-3 * abs(value)
        rows.append({
            "product": f"{name} of a European call, by finite difference", "model": BS, "reference": "Black-Scholes",
            "device": device, "price": estimate.value, "half_width": estimate.half_width, "paths": estimate.paths,
            "reference_value": value, "z": z, "pass": bool(ok),
            "verdict": f"within {THRESHOLD:.0f} standard errors plus 0.1% bump bias" if ok else "outside",
        })  # fmt: skip
    return rows


if __name__ == "__main__":
    gpu = None
    if gpu_available():
        import cupy as cp

        gpu = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    rows = []
    for device in (["gpu"] if gpu else []) + ["cpu"]:
        print(f"validating on the {device} ...", file=sys.stderr)
        rows += run(device)
    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"cpu": cpu_model(), "gpu": gpu, "os": platform.platform(), "python": platform.python_version()},
        "threshold": THRESHOLD,
        "paths": PATHS,
        "rows": rows,
    }
    target = Path(__file__).resolve().parent.parent / "mcpricer" / "data" / "validation.json"
    target.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    failed = [r for r in rows if not r["pass"]]
    print(f"{len(rows) - len(failed)} of {len(rows)} checks pass")
    for r in failed:
        print("  FAILED:", r["product"], r["model"], r["device"], r["verdict"], f"z={r['z']:.2f}")
    sys.exit(1 if failed else 0)
