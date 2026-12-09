"""From the sums the core returns to estimates with standard errors."""

from collections.abc import Mapping
from math import sqrt

import numpy as np

from ..estimate import Estimate

Y, YY, Y_BASE, C, CC, YC, Y_PREV = range(7)


class Sums:
    """Sums over independent samples, for every scenario.

    The core accumulates, besides each scenario's own sums, its cross products with the base scenario and with
    the scenario run just before it. Those are the covariances a finite difference needs: with common random
    numbers the bumped and the base prices move together, and the error of their difference is far smaller than
    the errors of the two prices.
    """

    def __init__(self, n_scen: int) -> None:
        self.sums = np.zeros((n_scen, 7))
        self.samples = 0

    def add(self, sums: np.ndarray, samples: int) -> None:
        self.sums += sums
        self.samples += samples

    def mean(self, s: int) -> float:
        return float(self.sums[s, Y] / self.samples)

    def _cov(self, s: int, t: int) -> float:
        n = self.samples
        if s == t:
            cross = self.sums[s, YY]
        elif t == 0 or s == 0:
            cross = self.sums[max(s, t), Y_BASE]
        elif abs(s - t) == 1:
            cross = self.sums[max(s, t), Y_PREV]
        else:
            raise ValueError(f"the covariance between scenarios {s} and {t} was not accumulated")
        return float(cross - self.sums[s, Y] * self.sums[t, Y] / n) / (n - 1)

    def combination(self, weights: Mapping[int, float], paths: int) -> Estimate:
        """Estimate of sum(weight * price of scenario), with the standard error of the combination."""
        items = list(weights.items())
        value = sum(a * self.mean(s) for s, a in items)
        variance = sum(a * b * self._cov(s, t) for s, a in items for t, b in items)
        return Estimate(value, sqrt(max(variance, 0.0) / self.samples), paths)

    def with_control(self, s: int, expectation: float, paths: int) -> tuple[Estimate, float, float]:
        """Scenario price corrected by its control variate: (estimate, beta, variance kept).

        `variance kept` is 1 - correlation^2: the fraction of the plain variance that remains.
        """
        n = self.samples
        row = self.sums[s]
        var_y = (row[YY] - row[Y] ** 2 / n) / (n - 1)
        var_c = (row[CC] - row[C] ** 2 / n) / (n - 1)
        cov = (row[YC] - row[Y] * row[C] / n) / (n - 1)
        if var_c <= 0 or var_y <= 0:
            return self.combination({s: 1.0}, paths), 0.0, 1.0
        beta = cov / var_c
        kept = max(1.0 - cov * cov / (var_y * var_c), 0.0)
        value = row[Y] / n - beta * (row[C] / n - expectation)
        return Estimate(float(value), sqrt(var_y * kept / n), paths), float(beta), float(kept)


class RandomisedSums:
    """Scenario means of several independent randomisations of a Sobol point set.

    Points inside one randomisation are not independent, so the error comes from the spread between
    randomisations, each of which is an unbiased estimate.
    """

    def __init__(self, n_scen: int) -> None:
        self.means: list[np.ndarray] = []
        self.samples = 0
        self.n_scen = n_scen

    def add(self, sums: np.ndarray, samples: int) -> None:
        self.means.append(sums[:, Y] / samples)
        self.samples += samples

    def mean(self, s: int) -> float:
        return float(np.mean([m[s] for m in self.means]))

    def combination(self, weights: Mapping[int, float], paths: int) -> Estimate:
        values = np.array([sum(a * m[s] for s, a in weights.items()) for m in self.means])
        error = float(values.std(ddof=1) / sqrt(len(values))) if len(values) > 1 else float("nan")
        return Estimate(float(values.mean()), error, paths)
