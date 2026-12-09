"""A handful of simulated paths of a product's underlying level, for display."""

from dataclasses import dataclass, replace

import numpy as np

from .engine.build import build, time_grid
from .engine.layout import Agg, Bar, Pay, Rng
from .engine.run import _Runner, sobol_directions
from .models import Model
from .products import resolve_underlying


@dataclass(frozen=True)
class SamplePaths:
    times: np.ndarray
    """Grid times, starting at 0."""
    levels: np.ndarray
    """levels[p, j]: the level of path p at times[j]."""
    marks: dict
    """Dates and levels worth drawing: observation dates, barriers, strike."""


def sample_paths(product, model: Model, count: int = 100, seed: int = 0, min_steps: int = 120) -> SamplePaths:
    """`count` paths of the level `product` pays on, on the product's own dates refined to at least `min_steps`.

    They are the first `count` paths `price` simulates with the same seed when the grids coincide; with a finer
    display grid they are different draws of the same process.
    """
    spec = product.spec()
    spec = replace(spec, underlying=resolve_underlying(spec.underlying, model.spot))
    own = time_grid(spec, model, None).times
    uniform = tuple(spec.maturity * (k + 1) / min_steps for k in range(min_steps))
    times = tuple(sorted({round(t, 10) for t in (*own, *uniform)}))
    plain = replace(
        spec, payoff=Pay.FORWARD, obs_times=times, monitor_times=(), average_times=(), continuous=False,
        barrier_type=Bar.NONE, autocall_barrier=(), coupon_barrier=(), coupon=(), include_start=False,
    )  # fmt: skip
    plan = build(plain, [model], steps_per_year=None, antithetic=False, rng=Rng.PHILOX, control="none")
    runner = _Runner(plan, "cpu", "double", sobol_directions()[:1], None)
    levels, _ = runner.store(count, 0, seed)
    und = spec.underlying
    performances = np.array(model.spot) / np.array(und.fixing)
    if und.agg == Agg.BASKET:
        start = float(np.dot(und.weights, performances))
    elif und.agg == Agg.WORST:
        start = float(performances.min())
    elif und.agg == Agg.BEST:
        start = float(performances.max())
    else:
        start = float(performances[und.asset])
    grid = np.concatenate([[0.0], plan.grid.times])
    levels = np.concatenate([np.full((count, 1), start), levels], axis=1)
    marks = {
        "strike": spec.strike if spec.payoff != Pay.LOOKBACK or not spec.lookback_floating else None,
        "barrier": spec.barrier if spec.barrier_type != Bar.NONE else None,
        "observation_times": list(spec.obs_times or spec.average_times or spec.monitor_times),
        "autocall_barrier": [b if b < 1e29 else None for b in spec.autocall_barrier] or None,
        "coupon_barrier": list(spec.coupon_barrier) or None,
        "ki_barrier": spec.ki_barrier if spec.payoff == Pay.AUTOCALL else None,
    }
    return SamplePaths(grid, levels, marks)
