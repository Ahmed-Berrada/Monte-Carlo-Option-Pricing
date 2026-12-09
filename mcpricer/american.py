"""Early exercise by regression: the Longstaff-Schwartz method (2001).

The exercise rule is fitted on one set of paths and the option is valued on a second, independent set. A rule
that is fixed before the valuation paths are drawn cannot use their future, so the result is an unbiased estimate
of the value of that rule, which is a lower bound on the option's true price.
"""

import time
from dataclasses import dataclass, field, replace

import numpy as np

from .estimate import Estimate
from .models import Model
from .products import Kind, ProductSpec, Single, Underlying, _check, _schedule, resolve_underlying
from .result import Result


@dataclass(frozen=True)
class American:
    """An option that can be exercised on any of its exercise dates (Bermudan; many dates approach American).

    `exercise` is a number of equally spaced dates ending at maturity, or explicit dates.
    """

    strike: float
    maturity: float
    kind: Kind = "put"
    exercise: "int | tuple[float, ...]" = 50
    underlying: Underlying = field(default_factory=Single)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        from .engine.layout import Pay

        cp = _check(self.maturity, self.kind)
        times = _schedule(self.exercise, self.maturity, "exercise")
        if abs(times[-1] - self.maturity) > 1e-9:
            raise ValueError("the last exercise date must be the maturity")
        return ProductSpec(
            Pay.VANILLA, self.maturity, self.underlying, self.strike, cp, self.notional, obs_times=times,
            path_dependent=True,
        )  # fmt: skip


def _basis(xp, moneyness, degree: int):
    """Polynomials in the level over the strike: 1, x, x^2, ..."""
    return xp.stack([moneyness**d for d in range(degree + 1)], axis=1)


def price_american(
    product: American,
    model: Model,
    *,
    paths: int = 1 << 18,
    seed: int = 0,
    device: str = "auto",
    steps_per_year: int | None = None,
    precision: str = "double",
    degree: int = 3,
    cpu_threads: int | None = None,
) -> Result:
    """Lower-bound price of `product` by Longstaff-Schwartz.

    `paths` are used twice: once to fit the exercise rule, once (fresh paths) to value it. The regression uses
    polynomials of `degree` in the level, fitted on the paths that are in the money, as in the original paper.
    """
    from .engine.build import build
    from .engine.layout import Rng
    from .engine.run import _Runner, resolve_device, sobol_directions

    if paths < 100:
        raise ValueError("Longstaff-Schwartz needs at least 100 paths")
    spec = product.spec()
    spec = replace(spec, underlying=resolve_underlying(spec.underlying, model.spot))
    plan = build(spec, [model], steps_per_year=steps_per_year, antithetic=False, rng=Rng.PHILOX, control="none")
    device = resolve_device(device)
    runner = _Runner(plan, device, precision, sobol_directions()[:1], cpu_threads)

    times = np.array(spec.obs_times)
    discounts = np.array([model.rate.discount(t) for t in times])
    step_df = discounts[1:] / discounts[:-1]
    strike, cp = spec.strike, spec.cp
    started = time.perf_counter()

    def intrinsic(xp, level):
        return xp.maximum(cp * (level - strike), 0.0)

    # Pass 1: fit the continuation value at every exercise date, last to first.
    levels, xp = runner.store(paths, 0, seed)
    m = len(times)
    value = intrinsic(xp, levels[:, -1])
    coefficients: list = [None] * m
    for k in range(m - 2, -1, -1):
        value = value * step_df[k]
        exercise = intrinsic(xp, levels[:, k])
        itm = exercise > 0
        if int(itm.sum()) > 4 * (degree + 1):
            design = _basis(xp, levels[itm, k] / strike, degree)
            # Normal equations: the system is tiny and the basis is well scaled around the strike.
            beta = xp.linalg.solve(design.T @ design, design.T @ value[itm])
            coefficients[k] = beta
            continuation = design @ beta
            chosen = exercise[itm] > continuation
            updated = value[itm]
            updated[chosen] = exercise[itm][chosen]
            value[itm] = updated
    del levels

    # Pass 2: apply the fitted rule to fresh paths.
    levels, xp = runner.store(paths, paths, seed)
    cash = intrinsic(xp, levels[:, -1]) * discounts[-1]
    alive = xp.ones(paths, dtype=bool)
    payoff = xp.zeros(paths)
    exercised_at = xp.full(paths, m - 1)
    for k in range(m - 1):
        beta = coefficients[k]
        if beta is None:
            continue
        exercise = intrinsic(xp, levels[:, k])
        continuation = _basis(xp, levels[:, k] / strike, degree) @ beta
        now = alive & (exercise > 0) & (exercise > continuation)
        payoff[now] = exercise[now] * discounts[k]
        exercised_at[now] = k
        alive &= ~now
    payoff[alive] = cash[alive]
    payoff *= spec.notional
    mean = float(payoff.mean())
    error = float(payoff.std(ddof=1)) / np.sqrt(paths)
    early = float((exercised_at < m - 1).mean())
    seconds = time.perf_counter() - started

    european = float((intrinsic(xp, levels[:, -1]) * discounts[-1]).mean()) * spec.notional
    return Result(
        Estimate(mean, error, paths),
        diagnostics={"early_exercise_probability": early, "european_value_same_paths": european},
        seconds=seconds,
        meta={
            "device": device, "precision": precision, "method": "longstaff-schwartz", "bound": "lower",
            "exercise_dates": m, "degree": degree, "steps": len(plan.grid.times), "seed": seed,
            "fit_paths": paths,
        },
    )  # fmt: skip
