"""What a simulation returns, and the arithmetic shared by every backend."""

from dataclasses import dataclass
from math import exp, sqrt

from .option import Option

Z_95 = 1.959963984540054
"""Two-sided 95 % quantile of the standard normal."""


@dataclass(frozen=True)
class Estimate:
    """A Monte Carlo price with its statistical error."""

    price: float
    std_error: float
    paths: int
    """Number of simulated terminal prices (an antithetic pair counts as two)."""

    @property
    def value(self) -> float:
        """The estimate itself. Same number as `price`, for estimates that are not prices (a delta, a P&L)."""
        return self.price

    @property
    def half_width(self) -> float:
        """Half-width of the 95 % confidence interval."""
        return Z_95 * self.std_error

    def contains(self, value: float) -> bool:
        """Whether `value` lies inside the 95 % confidence interval."""
        return abs(self.price - value) <= self.half_width


class RunningStats:
    """Mean and standard error of a stream of samples, without keeping the samples."""

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0

    def add(self, total: float, total_sq: float, count: int) -> None:
        self.total += total
        self.total_sq += total_sq
        self.count += count

    def estimate(self, paths: int) -> Estimate:
        n = self.count
        if n < 2:
            raise ValueError("at least two samples are needed for a standard error")
        mean = self.total / n
        variance = max(self.total_sq - n * mean * mean, 0.0) / (n - 1)
        return Estimate(price=mean, std_error=sqrt(variance / n), paths=paths)


def discounted_payoffs(xp, option: Option, z):
    """Discounted payoff for each standard normal draw in `z`.

    `xp` is the array module (NumPy or CuPy), so the CPU and GPU backends run the same expression.
    """
    drift = (option.rate - 0.5 * option.volatility**2) * option.maturity
    diffusion = option.volatility * sqrt(option.maturity)
    terminal = option.spot * xp.exp(drift + diffusion * z)
    intrinsic = terminal - option.strike if option.kind == "call" else option.strike - terminal
    return exp(-option.rate * option.maturity) * xp.maximum(intrinsic, 0.0)


def sample_plan(paths: int, antithetic: bool, chunk: int) -> tuple[int, list[int]]:
    """Number of independent samples and how they are split into chunks.

    With antithetic variates each sample is a pair (Z, -Z), so `paths` must be even.
    """
    if paths < 2:
        raise ValueError("paths must be at least 2")
    if antithetic and paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    if chunk < 1:
        raise ValueError("chunk must be positive")
    samples = paths // 2 if antithetic else paths
    sizes = [chunk] * (samples // chunk)
    if samples % chunk:
        sizes.append(samples % chunk)
    return samples, sizes
