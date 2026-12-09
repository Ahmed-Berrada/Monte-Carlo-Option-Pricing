"""Implied volatility surfaces and the local volatility they imply.

A surface is stored as SVI slices (Gatheral 2004): for each quoted maturity, the total implied variance
w = sigma_implied^2 * T as a function of log-forward-moneyness k = ln(K / F):

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + s^2))

Between maturities w is interpolated linearly in time at fixed k, which keeps the surface free of calendar
arbitrage whenever the slices themselves do not cross.

Dupire's local variance then follows from w and its derivatives (Gatheral 2006, eq. 1.10):

    sigma_loc^2 = (dw/dT) / (1 - k/w * dw/dk + 1/4 * (-1/4 - 1/w + k^2/w^2) * (dw/dk)^2 + 1/2 * d2w/dk2)
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .curves import Curve, as_curve
from .models import LocalVolSurface


@dataclass(frozen=True)
class SviSlice:
    """One maturity of the surface, in Gatheral's raw parametrisation."""

    a: float
    b: float
    rho: float
    m: float
    s: float

    def w(self, k):
        d = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * d + np.sqrt(d * d + self.s * self.s))

    def dw(self, k):
        d = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + d / np.sqrt(d * d + self.s * self.s))

    def d2w(self, k):
        d = np.asarray(k, dtype=float) - self.m
        return self.b * self.s * self.s / (d * d + self.s * self.s) ** 1.5


def fit_svi(k: Sequence[float], total_variance: Sequence[float], weights: Sequence[float] | None = None) -> SviSlice:
    """Least-squares SVI fit of one maturity. Needs SciPy."""
    from scipy.optimize import least_squares

    k, w = np.asarray(k, dtype=float), np.asarray(total_variance, dtype=float)
    weights = np.ones_like(k) if weights is None else np.asarray(weights, dtype=float)

    def residuals(p):
        return weights * (SviSlice(*p).w(k) - w)

    level = float(w.min())
    best = None
    for rho0 in (-0.5, 0.0, 0.5):  # a few starts: the problem is not convex
        start = [0.5 * level, 0.5 * max(level, 1e-4) / max(np.ptp(k), 0.1) + 0.05, rho0, 0.0, 0.2]
        fit = least_squares(
            residuals, start, bounds=([-1.0, 1e-6, -0.999, -2.0, 1e-3], [float(w.max()), 10.0, 0.999, 2.0, 5.0])
        )
        if best is None or fit.cost < best.cost:
            best = fit
    return SviSlice(*map(float, best.x))


@dataclass(frozen=True)
class VolSurface:
    """SVI slices at increasing maturities."""

    times: tuple[float, ...]
    slices: tuple[SviSlice, ...]

    def __post_init__(self) -> None:
        if len(self.times) != len(self.slices) or not self.times:
            raise ValueError("one slice per maturity is needed")
        if any(b <= a for a, b in zip((0.0, *self.times), self.times, strict=False)):
            raise ValueError("maturities must be positive and increasing")

    def _bracket(self, t: float) -> tuple[int, float]:
        """Index of the slice at or after t, and the weight of that slice in the interpolation."""
        times = self.times
        if t <= times[0]:
            return 0, t / times[0]
        if t >= times[-1]:
            return len(times) - 1, 1.0 + (t - times[-1]) / (times[-1] - times[-2]) if len(times) > 1 else t / times[-1]
        i = int(np.searchsorted(times, t))
        return i, (t - times[i - 1]) / (times[i] - times[i - 1])

    def _blend(self, name: str, k, t: float):
        """A slice function interpolated in time; before the first maturity total variance grows from zero."""
        i, weight = self._bracket(t)
        after = getattr(self.slices[i], name)(k)
        if i == 0:
            return weight * after
        if i == len(self.times) - 1 and weight > 1.0 and len(self.times) == 1:
            return weight * after
        before = getattr(self.slices[i - 1], name)(k)
        return before + weight * (after - before)

    def total_variance(self, k, t: float):
        return self._blend("w", k, t)

    def implied_vol(self, k, t: float):
        return np.sqrt(np.maximum(self.total_variance(k, t), 0.0) / t)

    def dw_dt(self, k, t: float):
        i, _ = self._bracket(t)
        after = self.slices[i].w(k)
        if i == 0 or len(self.times) == 1:
            return after / self.times[i]
        return (after - self.slices[i - 1].w(k)) / (self.times[i] - self.times[i - 1])

    def calendar_arbitrage(self, k_ranges: Sequence[tuple[float, float]] | None = None) -> float:
        """Largest decrease of total variance from one maturity to the next (0 when there is none).

        `k_ranges` gives, per maturity, the log-moneyness range to look at: the range that was quoted. A slice
        says nothing reliable outside it. Default: two standard deviations of the at-the-money volatility.
        """
        worst = 0.0
        for i in range(len(self.slices) - 1):
            before, after = self.slices[i], self.slices[i + 1]
            if k_ranges is None:
                width = 2.0 * float(np.sqrt(max(before.w(0.0), 1e-8)))
                lo, hi = -width, width
            else:
                lo, hi = k_ranges[i]
            k = np.linspace(lo, hi, 201)
            worst = max(worst, float(np.max(before.w(k) - after.w(k))))
        return max(worst, 0.0)

    def local_vol(self, k, t: float, floor: float = 0.01, cap: float = 3.0):
        """Dupire local volatility at log-forward-moneyness k and time t."""
        w = np.maximum(self.total_variance(k, t), 1e-12)
        dk = self._blend("dw", k, t)
        d2k = self._blend("d2w", k, t)
        k = np.asarray(k, dtype=float)
        density = 1.0 - k / w * dk + 0.25 * (-0.25 - 1.0 / w + k * k / (w * w)) * dk * dk + 0.5 * d2k
        slope = self.dw_dt(k, t)
        # Far outside the quoted strikes the extrapolated slices can cross or lose convexity, and Dupire's ratio
        # stops meaning anything there: fall back on the implied volatility at that point.
        usable = (slope > 0.0) & (density > 1e-3)
        variance = np.where(usable, slope / np.where(usable, density, 1.0), w / t)
        return np.clip(np.sqrt(variance), floor, cap)


def dupire_surface(surface: VolSurface, spot: float, rate: "float | Curve" = 0.0,
                   dividend: "float | Curve" = 0.0) -> LocalVolSurface:  # fmt: skip
    """The local volatility of an asset whose vanilla options are quoted by `surface`.

    The result is a function of time and of the price itself (through x = ln(S / spot)), so it stays where it is
    when the spot is bumped.
    """
    r, q = as_curve(rate), as_curve(dividend)
    first = surface.times[0]

    def sigma(t: float, x: np.ndarray) -> np.ndarray:
        # Local volatility at t = 0 is the limit from the right; a small positive time avoids 0 / 0.
        t = max(t, 1e-3 * first)
        log_forward = r.integral(0.0, t) - q.integral(0.0, t)
        return surface.local_vol(np.asarray(x) - log_forward, t)

    return LocalVolSurface(sigma, float(spot))
