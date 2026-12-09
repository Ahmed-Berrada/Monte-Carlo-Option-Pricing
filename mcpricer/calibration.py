"""Fitting models to quoted vanilla options. Needs SciPy (`pip install mcpricer[calibration]`)."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import analytic
from .curves import Curve, as_curve
from .heston import heston_price
from .models import Heston
from .surface import VolSurface, fit_svi


@dataclass(frozen=True)
class Quote:
    """An implied volatility quoted for one strike and maturity, optionally with its bid-ask half-spread."""

    maturity: float
    strike: float
    vol: float
    half_spread: float = 0.0


SAMPLE_QUOTES = Path(__file__).resolve().parent / "data" / "sample_quotes.csv"
"""A synthetic surface shipped with the package (see tools/make_sample_quotes.py). Not market data."""
SAMPLE_MARKET = {"spot": 100.0, "rate": 0.03, "dividend": 0.015}


def load_quotes(path: "str | Path" = SAMPLE_QUOTES) -> list[Quote]:
    """Quotes from a CSV file with columns maturity, strike, vol and, optionally, half_spread.

    Lines starting with # are comments. Volatilities are decimals (0.2 for 20 %), maturities are in years.
    """
    rows = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line and line[0] != "#"]
    header = [name.strip() for name in rows[0].split(",")]
    if header[:3] != ["maturity", "strike", "vol"]:
        raise ValueError("expected a header starting with maturity,strike,vol")
    quotes = []
    for row in rows[1:]:
        cells = [float(cell) for cell in row.split(",")]
        quotes.append(Quote(cells[0], cells[1], cells[2], cells[3] if len(cells) > 3 else 0.0))
    return quotes


@dataclass(frozen=True)
class HestonFit:
    model: Heston
    rmse: float
    """Root mean square error in implied volatility."""
    max_error: float
    inside_spread: float
    """Share of quotes repriced within their bid-ask half-spread (NaN when no spread was given)."""
    feller: float
    """2 kappa theta / xi^2: below 1, the variance process reaches zero."""


def _heston_vols(quotes: Sequence[Quote], spot, r: Curve, q: Curve, params) -> np.ndarray:
    out = np.empty(len(quotes))
    maturities = sorted({qt.maturity for qt in quotes})
    for t in maturities:
        index = [i for i, qt in enumerate(quotes) if qt.maturity == t]
        strikes = np.array([quotes[i].strike for i in index])
        discount = r.discount(t)
        forward = spot * q.discount(t) / discount
        # Out-of-the-money options: their prices are the most sensitive to volatility.
        calls = heston_price(spot, strikes, t, *tuple(params), rate=r, dividend=q)
        for i, strike, call in zip(index, strikes, calls, strict=True):
            if strike >= forward:
                out[i] = analytic.implied_vol(call, forward, strike, t, discount, "call")
            else:
                put = call - discount * (forward - strike)
                out[i] = analytic.implied_vol(put, forward, strike, t, discount, "put")
    return out


def calibrate_heston(quotes: Sequence[Quote], spot: float, rate: "float | Curve" = 0.0,
                     dividend: "float | Curve" = 0.0, start: Sequence[float] | None = None) -> HestonFit:  # fmt: skip
    """Heston parameters that minimise the squared implied-volatility errors over `quotes`.

    Quotes with a bid-ask spread are weighted by its inverse: tight quotes count more.
    """
    from scipy.optimize import least_squares

    r, q = as_curve(rate), as_curve(dividend)
    vols = np.array([qt.vol for qt in quotes])
    spreads = np.array([qt.half_spread for qt in quotes])
    weights = 1.0 / np.maximum(spreads, 1e-4) if spreads.any() else np.ones_like(vols)
    weights = weights / weights.mean()

    def residuals(p):
        model = _heston_vols(quotes, spot, r, q, p)
        return weights * np.nan_to_num(model - vols, nan=1.0)

    atm = float(np.median(vols)) ** 2
    starts = [start] if start is not None else [(atm, 2.0, atm, 0.5, -0.5), (atm, 0.5, atm, 1.0, -0.8)]
    bounds = ([1e-4, 0.05, 1e-4, 0.05, -0.99], [1.0, 20.0, 1.0, 3.0, 0.99])
    best = None
    for guess in starts:
        fit = least_squares(residuals, guess, bounds=bounds, x_scale=[0.05, 1.0, 0.05, 0.5, 0.5])
        if best is None or fit.cost < best.cost:
            best = fit
    v0, kappa, theta, xi, rho = map(float, best.x)
    errors = _heston_vols(quotes, spot, r, q, best.x) - vols
    inside = float(np.mean(np.abs(errors) <= spreads)) if spreads.any() else float("nan")
    return HestonFit(
        Heston(spot, v0, kappa, theta, xi, rho, rate=r, dividend=q),
        float(np.sqrt(np.mean(errors**2))), float(np.max(np.abs(errors))), inside, 2 * kappa * theta / xi**2,
    )  # fmt: skip


def fit_surface(quotes: Sequence[Quote], spot: float, rate: "float | Curve" = 0.0,
                dividend: "float | Curve" = 0.0) -> VolSurface:  # fmt: skip
    """An SVI slice per quoted maturity. Raises if the slices cross inside the quoted strikes (calendar arbitrage)."""
    r, q = as_curve(rate), as_curve(dividend)
    times = tuple(sorted({qt.maturity for qt in quotes}))
    slices, ranges = [], []
    for t in times:
        chosen = [qt for qt in quotes if qt.maturity == t]
        if len(chosen) < 5:
            raise ValueError(f"maturity {t}: an SVI slice needs at least 5 quotes")
        forward = spot * q.discount(t) / r.discount(t)
        k = np.log(np.array([qt.strike for qt in chosen]) / forward)
        w = np.array([qt.vol for qt in chosen]) ** 2 * t
        slices.append(fit_svi(k, w))
        ranges.append((float(k.min()), float(k.max())))
    surface = VolSurface(times, tuple(slices))
    crossing = surface.calendar_arbitrage(ranges)
    if crossing > 1e-5:
        raise ValueError(f"the fitted slices cross: total variance falls by up to {crossing:.2e} between maturities")
    return surface
