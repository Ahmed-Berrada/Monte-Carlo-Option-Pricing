"""CPU backends: a pure Python loop (the baseline) and a vectorised NumPy version."""

from math import exp, sqrt

import numpy as np

from .estimate import Estimate, RunningStats, discounted_payoffs, sample_plan
from .option import Option

DEFAULT_CHUNK = 1 << 22
"""Samples per batch: about 32 MB of float64 per temporary, whatever the total number of paths."""


def price_loop(option: Option, paths: int, seed: int = 0) -> Estimate:
    """One path at a time in the interpreter. Slow on purpose: the baseline the others are compared to."""
    if paths < 2:
        raise ValueError("paths must be at least 2")
    rng = np.random.default_rng(seed)
    drift = (option.rate - 0.5 * option.volatility**2) * option.maturity
    diffusion = option.volatility * sqrt(option.maturity)
    discount = exp(-option.rate * option.maturity)
    sign = 1.0 if option.kind == "call" else -1.0
    stats = RunningStats()
    for _ in range(paths):
        terminal = option.spot * exp(drift + diffusion * rng.standard_normal())
        payoff = discount * max(sign * (terminal - option.strike), 0.0)
        stats.add(payoff, payoff * payoff, 1)
    return stats.estimate(paths)


def price_numpy(
    option: Option, paths: int, seed: int = 0, *, antithetic: bool = False, chunk: int = DEFAULT_CHUNK
) -> Estimate:
    """Vectorised NumPy, in batches so memory stays flat as `paths` grows.

    With `antithetic=True` each draw Z is paired with -Z and the pair's mean payoff is one sample:
    same number of terminal prices, smaller standard error.
    """
    _, sizes = sample_plan(paths, antithetic, chunk)
    rng = np.random.default_rng(seed)
    stats = RunningStats()
    for size in sizes:
        z = rng.standard_normal(size)
        samples = discounted_payoffs(np, option, z)
        if antithetic:
            samples = 0.5 * (samples + discounted_payoffs(np, option, -z))
        stats.add(float(samples.sum()), float(np.square(samples).sum()), size)
    return stats.estimate(paths)
