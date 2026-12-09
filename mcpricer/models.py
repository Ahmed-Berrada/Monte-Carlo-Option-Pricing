"""The dynamics of the underlying assets under the risk-neutral measure."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

from .curves import Curve, as_curve, as_curves
from .engine.layout import MAX_ASSETS


def _floats(value, what: str) -> tuple[float, ...]:
    values = (float(value),) if isinstance(value, (int, float)) else tuple(float(v) for v in value)
    if not values or len(values) > MAX_ASSETS:
        raise ValueError(f"{what}: between 1 and {MAX_ASSETS} assets are supported")
    return values


def _per_asset(value, n: int, what: str) -> tuple[float, ...]:
    values = (float(value),) * n if isinstance(value, (int, float)) else tuple(float(v) for v in value)
    if len(values) != n:
        raise ValueError(f"{what}: expected {n} entries, got {len(values)}")
    return values


def _correlation(value, n: int) -> tuple[tuple[float, ...], ...]:
    if value is None:
        matrix = np.eye(n)
    elif isinstance(value, (int, float)):
        matrix = np.full((n, n), float(value))
        np.fill_diagonal(matrix, 1.0)
    else:
        matrix = np.array(value, dtype=float)
    if matrix.shape != (n, n) or not np.allclose(matrix, matrix.T) or not np.allclose(np.diag(matrix), 1.0):
        raise ValueError(f"correlation must be a symmetric {n}x{n} matrix with ones on the diagonal")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError("correlation matrix is not positive definite") from None
    return tuple(tuple(float(x) for x in row) for row in matrix)


class _Model:
    """What every model shares: spots, a rate curve, dividend yields and a correlation matrix."""

    spot: tuple[float, ...]
    rate: Curve
    dividend: tuple[Curve, ...]
    correlation: tuple[tuple[float, ...], ...]

    def _normalise(self) -> None:
        set_ = object.__setattr__
        set_(self, "spot", _floats(self.spot, "spot"))
        if any(s <= 0 for s in self.spot):
            raise ValueError("spots must be positive")
        n = len(self.spot)
        set_(self, "rate", as_curve(self.rate))
        set_(self, "dividend", as_curves(self.dividend, n, "dividend"))
        set_(self, "correlation", _correlation(self.correlation, n))

    @property
    def n_assets(self) -> int:
        return len(self.spot)

    def cholesky(self) -> np.ndarray:
        return np.linalg.cholesky(np.array(self.correlation))

    def forward(self, asset: int, t: float) -> float:
        """Forward price of `asset` for delivery at t."""
        carry = self.rate.integral(0.0, t) - self.dividend[asset].integral(0.0, t)
        return self.spot[asset] * float(np.exp(carry))

    def bumped(self, *, spot: "float | Sequence[float]" = 1.0, vol: float = 0.0, rate: float = 0.0):
        """A copy with spots multiplied by `spot`, volatilities moved by `vol` and rates by `rate`."""
        factors = _per_asset(spot, self.n_assets, "spot")
        moved = replace(
            self, spot=tuple(s * f for s, f in zip(self.spot, factors, strict=False)), rate=self.rate.shifted(rate)
        )
        return moved._with_vol_shift(vol) if vol else moved


@dataclass(frozen=True)
class BlackScholes(_Model):
    """Geometric Brownian motion, one per asset, with deterministic rates, dividend yields and volatilities.

    Scalars apply to every asset; `vol`, `dividend` and `rate` also accept a `Curve` for a term structure.
    """

    spot: "float | Sequence[float]"
    vol: "float | Curve | Sequence[float | Curve]"
    rate: "float | Curve" = 0.0
    dividend: "float | Curve | Sequence[float | Curve]" = 0.0
    correlation: "float | Sequence[Sequence[float]] | None" = None

    def __post_init__(self) -> None:
        self._normalise()
        object.__setattr__(self, "vol", as_curves(self.vol, self.n_assets, "vol"))
        if any(v <= 0 for curve in self.vol for v in curve.values):
            raise ValueError("volatilities must be positive")

    def _with_vol_shift(self, amount: float) -> "BlackScholes":
        return replace(self, vol=tuple(curve.shifted(amount) for curve in self.vol))


@dataclass(frozen=True)
class LocalVolSurface:
    """Local volatility sigma(t, S) of one asset, as a function of time and log-moneyness x = ln(S / ref)."""

    sigma: Callable[[float, np.ndarray], np.ndarray]
    ref: float


@dataclass(frozen=True)
class LocalVol(_Model):
    """Dupire local volatility: dS/S = (r - q) dt + sigma(t, S) dW, simulated with a log-Euler step.

    A volatility bump shifts the local volatility surface in parallel; a spot bump leaves the surface where it
    is in absolute terms (sticky strike).
    """

    spot: "float | Sequence[float]"
    surface: "LocalVolSurface | Sequence[LocalVolSurface]"
    rate: "float | Curve" = 0.0
    dividend: "float | Curve | Sequence[float | Curve]" = 0.0
    correlation: "float | Sequence[Sequence[float]] | None" = None
    vol_shift: float = 0.0

    def __post_init__(self) -> None:
        self._normalise()
        surfaces = (self.surface,) if isinstance(self.surface, LocalVolSurface) else tuple(self.surface)
        if len(surfaces) == 1:
            surfaces = surfaces * self.n_assets
        if len(surfaces) != self.n_assets:
            raise ValueError("one local volatility surface per asset is needed")
        object.__setattr__(self, "surface", surfaces)

    def _with_vol_shift(self, amount: float) -> "LocalVol":
        return replace(self, vol_shift=self.vol_shift + amount)


@dataclass(frozen=True)
class Heston(_Model):
    """Heston stochastic volatility, simulated with Andersen's quadratic-exponential scheme (QE-M).

    Each asset has its own variance process: dv = kappa (theta - v) dt + xi sqrt(v) dW_v, with correlation `rho`
    between an asset and its own variance. `correlation` links the parts of the price shocks that are independent
    of the variances, and the variance processes of different assets are independent of each other. With several
    assets the correlation between two returns is therefore a little below the entry of `correlation`:
    sqrt((1 - rho_i^2)(1 - rho_j^2)) times it, when the variances are near their means.
    """

    spot: "float | Sequence[float]"
    v0: "float | Sequence[float]"
    kappa: "float | Sequence[float]"
    theta: "float | Sequence[float]"
    xi: "float | Sequence[float]"
    rho: "float | Sequence[float]"
    rate: "float | Curve" = 0.0
    dividend: "float | Curve | Sequence[float | Curve]" = 0.0
    correlation: "float | Sequence[Sequence[float]] | None" = None

    def __post_init__(self) -> None:
        self._normalise()
        n = self.n_assets
        for name in ("v0", "kappa", "theta", "xi", "rho"):
            object.__setattr__(self, name, _per_asset(getattr(self, name), n, name))
        if any(v < 0 for v in self.v0) or any(x <= 0 for x in (*self.kappa, *self.theta, *self.xi)):
            raise ValueError("v0 must be non-negative; kappa, theta and xi must be positive")
        if any(abs(r) >= 1 for r in self.rho):
            raise ValueError("rho must lie strictly between -1 and 1")

    def _with_vol_shift(self, amount: float) -> "Heston":
        """Moves the initial and the long-run volatility (the square roots of v0 and theta) by `amount`."""
        move = lambda variance: (sqrt(variance) + amount) ** 2  # noqa: E731
        return replace(self, v0=tuple(map(move, self.v0)), theta=tuple(map(move, self.theta)))


Model = BlackScholes | LocalVol | Heston
