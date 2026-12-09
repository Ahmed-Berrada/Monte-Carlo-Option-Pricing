"""Piecewise-constant term structures for rates, dividend yields and Black-Scholes volatilities."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp


@dataclass(frozen=True)
class Curve:
    """An instantaneous value that is constant between pillars.

    `values[i]` applies on (times[i-1], times[i]], with times[-1] taken as 0; the last value extends to infinity,
    so `values` has one more entry than `times`. For a rate curve the values are continuously compounded forward
    rates per year.
    """

    times: tuple[float, ...] = ()
    values: tuple[float, ...] = (0.0,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "times", tuple(float(t) for t in self.times))
        object.__setattr__(self, "values", tuple(float(v) for v in self.values))
        if len(self.values) != len(self.times) + 1:
            raise ValueError("a curve needs one more value than it has pillar times")
        if any(t <= 0 for t in self.times) or any(b <= a for a, b in zip(self.times, self.times[1:], strict=False)):
            raise ValueError("pillar times must be positive and strictly increasing")

    @classmethod
    def flat(cls, value: float) -> "Curve":
        return cls((), (float(value),))

    def at(self, t: float) -> float:
        """The value just before time t."""
        for pillar, value in zip(self.times, self.values, strict=False):
            if t <= pillar:
                return value
        return self.values[-1]

    def _integral(self, t0: float, t1: float, power: int) -> float:
        if t1 < t0:
            raise ValueError("t1 must not be before t0")
        total, left = 0.0, 0.0
        for pillar, value in zip((*self.times, float("inf")), self.values, strict=False):
            lo, hi = max(left, t0), min(pillar, t1)
            if hi > lo:
                total += value**power * (hi - lo)
            left = pillar
        return total

    def integral(self, t0: float, t1: float) -> float:
        """Integral of the value over [t0, t1]."""
        return self._integral(t0, t1, 1)

    def integral_sq(self, t0: float, t1: float) -> float:
        """Integral of the squared value over [t0, t1] (total variance, for a volatility curve)."""
        return self._integral(t0, t1, 2)

    def discount(self, t: float) -> float:
        """exp(-integral from 0 to t), the discount factor when the curve holds rates."""
        return exp(-self.integral(0.0, t))

    def shifted(self, amount: float) -> "Curve":
        """The same curve moved up by `amount` everywhere."""
        return Curve(self.times, tuple(v + amount for v in self.values))


def as_curve(value: "float | Curve") -> Curve:
    return value if isinstance(value, Curve) else Curve.flat(float(value))


def as_curves(value: "float | Curve | Sequence[float | Curve]", n: int, what: str) -> tuple[Curve, ...]:
    """One curve per asset from a scalar, a curve, or a sequence of either."""
    if isinstance(value, (int, float, Curve)):
        return tuple(as_curve(value) for _ in range(n))
    curves = tuple(as_curve(v) for v in value)
    if len(curves) != n:
        raise ValueError(f"{what}: expected {n} entries, got {len(curves)}")
    return curves
