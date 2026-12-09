"""What `price` returns."""

from dataclasses import dataclass, field

from .estimate import Estimate


@dataclass(frozen=True)
class GreekEstimates:
    """Finite-difference sensitivities with common random numbers, each with its standard error.

    Per unit: delta and gamma per unit of spot (one entry per asset), vega per 1.00 of volatility, rho per 1.00 of
    rate. The bump sizes are in `Result.meta["bumps"]`.
    """

    delta: tuple[Estimate, ...]
    gamma: tuple[Estimate, ...]
    vega: Estimate
    rho: Estimate


@dataclass(frozen=True)
class Result:
    """A Monte Carlo price, its error, and how it was obtained."""

    estimate: Estimate
    greeks: GreekEstimates | None = None
    scenarios: dict[str, Estimate] = field(default_factory=dict)
    """Price under each requested scenario."""
    pnl: dict[str, Estimate] = field(default_factory=dict)
    """Scenario price minus base price, with the standard error of the difference."""
    diagnostics: dict = field(default_factory=dict)
    seconds: float = 0.0
    """Wall time of the simulation, compilation excluded."""
    meta: dict = field(default_factory=dict)

    @property
    def price(self) -> float:
        return self.estimate.price

    @property
    def std_error(self) -> float:
        return self.estimate.std_error

    @property
    def half_width(self) -> float:
        return self.estimate.half_width

    @property
    def paths(self) -> int:
        return self.estimate.paths

    def contains(self, value: float) -> bool:
        return self.estimate.contains(value)

    def __str__(self) -> str:
        return f"{self.price:.6g} ± {self.half_width:.2g} (95 %, {self.paths:,} paths, {self.meta.get('device')})"
