"""Every product against a reference that does not share code with the engine: a closed form where one exists,
an independent NumPy simulation otherwise."""

import itertools
from math import exp, hypot, log, sqrt

import numpy as np
import pytest
from conftest import assert_agrees
from reference import autocall_payoffs, bs_paths, mean_and_error

from mcpricer import (
    Asian,
    Autocall,
    Barrier,
    Basket,
    BestOf,
    BlackScholes,
    Curve,
    Digital,
    European,
    Forward,
    Lookback,
    Single,
    WorstOf,
    price,
)
from mcpricer import analytic as an

N = 1 << 19
TERM = BlackScholes(100, Curve((0.5,), (0.25, 0.18)), rate=Curve((0.3,), (0.03, 0.06)), dividend=0.02)
FLAT = BlackScholes(100, 0.25, rate=0.05, dividend=0.02)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_with_term_structures(device, kind):
    exact = an.european_price(100, 95, 1.0, TERM.rate, 0.02, TERM.vol[0], kind)
    assert_agrees(price(European(95, 1.0, kind), TERM, paths=N, seed=3, device=device), exact)


def test_forward_is_priced_at_its_exact_value(device):
    exact = TERM.rate.discount(1.0) * (TERM.forward(0, 1.0) - 90)
    assert_agrees(price(Forward(90, 1.0), TERM, paths=N, seed=4, device=device), exact)


def test_digital(device):
    exact = an.digital_price(100, 105, 1.0, TERM.rate, 0.02, TERM.vol[0], "put", cash=10)
    assert_agrees(price(Digital(105, 1.0, "put", cash=10), TERM, paths=N, seed=5, device=device), exact)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_geometric_asian(device, kind):
    times = tuple((k + 1) / 12 for k in range(12))
    exact = an.geometric_asian_price(100, 100, times, TERM.rate, 0.02, TERM.vol[0], kind=kind)
    result = price(Asian(100, 1.0, 12, kind, average="geometric"), TERM, paths=N, seed=6, device=device)
    assert_agrees(result, exact)


def test_arithmetic_asian_against_an_independent_simulation(device):
    times = np.arange(1, 13) / 12
    paths = bs_paths([100], [0.25], 0.05, [0.02], [[1.0]], times, 400_000, seed=1)[:, :, 0]
    ref, ref_error = mean_and_error(exp(-0.05) * np.maximum(paths.mean(axis=1) - 100, 0))
    plain = price(Asian(100, 1.0, 12), FLAT, paths=N, seed=7, device=device, control="none")
    controlled = price(Asian(100, 1.0, 12), FLAT, paths=N, seed=8, device=device)
    assert abs(plain.price - ref) < 4 * hypot(plain.std_error, ref_error)
    assert abs(controlled.price - ref) < 4 * hypot(controlled.std_error, ref_error)
    # The geometric average is almost the arithmetic one: the control must remove nearly all the variance.
    assert controlled.meta["control"]["variance_kept"] < 0.01
    assert controlled.std_error < 0.1 * plain.std_error


BARRIERS = list(
    itertools.product(["up-and-out", "down-and-out", "up-and-in", "down-and-in"], ["call", "put"], [90, 110])
)


@pytest.mark.parametrize(("direction", "kind", "strike"), BARRIERS)
def test_continuous_barrier_matches_reiner_rubinstein(device, direction, kind, strike):
    level = 120 if direction.startswith("up") else 85
    exact = an.barrier_price(100, strike, 1.0, level, direction, 0.05, 0.02, 0.25, kind, rebate=3.0)
    product = Barrier(strike, 1.0, level, direction, kind, rebate=3.0)
    result = price(product, FLAT, paths=N, seed=9, device=device)
    # One exact step is enough: the crossing probability between the two ends is in the payoff weight.
    assert result.meta["steps"] == 1 and result.meta["barrier_bridge"]
    assert_agrees(result, exact)


def test_in_plus_out_is_the_vanilla(device):
    kwargs = dict(paths=N, seed=10, device=device)
    knocked_in = price(Barrier(100, 1.0, 85, "down-and-in", "put"), FLAT, **kwargs)
    knocked_out = price(Barrier(100, 1.0, 85, "down-and-out", "put"), FLAT, **kwargs)
    vanilla = price(European(100, 1.0, "put"), FLAT, **kwargs)
    # Same seed, same paths: the identity holds path by path, not just on average.
    assert knocked_in.price + knocked_out.price == pytest.approx(vanilla.price, rel=1e-12)


def test_discrete_barrier_against_an_independent_simulation(device):
    times = np.arange(1, 13) / 12
    paths = bs_paths([100], [0.25], 0.05, [0.02], [[1.0]], times, 400_000, seed=2)[:, :, 0]
    alive = paths.max(axis=1) < 120
    ref, ref_error = mean_and_error(exp(-0.05) * np.maximum(paths[:, -1] - 95, 0) * alive)
    result = price(Barrier(95, 1.0, 120, "up-and-out", monitoring=12), FLAT, paths=N, seed=11, device=device)
    assert not result.meta["barrier_bridge"]
    assert abs(result.price - ref) < 4 * hypot(result.std_error, ref_error)
    # Monitoring twelve times a year misses crossings: the option is worth more than the continuous one.
    assert result.price > an.barrier_price(100, 95, 1.0, 120, "up-and-out", 0.05, 0.02, 0.25) + 5 * result.std_error


LOOKBACKS = [("call", None), ("put", None), ("call", 105), ("call", 95), ("put", 95), ("put", 105)]


@pytest.mark.parametrize(("kind", "strike"), LOOKBACKS)
def test_continuous_lookback_matches_the_closed_form(device, kind, strike):
    exact = an.lookback_price(100, 1.0, 0.05, 0.02, 0.25, kind, strike)
    result = price(Lookback(1.0, kind, strike), FLAT, paths=N, seed=12, device=device, antithetic=True)
    assert result.meta["steps"] == 1
    assert_agrees(result, exact)


def test_discrete_lookback_against_an_independent_simulation(device):
    times = np.arange(1, 53) / 52
    paths = bs_paths([100], [0.25], 0.05, [0.02], [[1.0]], times, 300_000, seed=3)[:, :, 0]
    floor = np.minimum(paths.min(axis=1), 100.0)
    ref, ref_error = mean_and_error(exp(-0.05) * (paths[:, -1] - floor))
    result = price(Lookback(1.0, "call", monitoring=52), FLAT, paths=N, seed=13, device=device)
    assert abs(result.price - ref) < 4 * hypot(result.std_error, ref_error)


TWO = BlackScholes([100, 50], [0.2, 0.3], rate=0.03, dividend=[0.01, 0.0], correlation=0.4)


def _margrabe(maturity: float) -> tuple[float, float, float]:
    """Discounted expectations of the two performances and of the excess of the first over the second."""
    sigma = sqrt(0.2**2 + 0.3**2 - 2 * 0.4 * 0.2 * 0.3) * sqrt(maturity)
    first, second = exp(-0.01 * maturity), 1.0
    d1 = (log(first / second) + 0.5 * sigma**2) / sigma
    return first, second, first * an.norm_cdf(d1) - second * an.norm_cdf(d1 - sigma)


def test_best_and_worst_of_two_match_margrabe(device):
    first, second, exchange = _margrabe(2.0)
    kwargs = dict(paths=N, seed=14, device=device)
    assert_agrees(price(European(1e-12, 2.0, underlying=BestOf()), TWO, **kwargs), second + exchange)
    assert_agrees(price(European(1e-12, 2.0, underlying=WorstOf()), TWO, **kwargs), first - exchange)


def test_basket_and_single_asset_of_several(device):
    first, second, _ = _margrabe(2.0)
    kwargs = dict(paths=N, seed=15, device=device)
    assert_agrees(price(Forward(0.0, 2.0, underlying=Basket([0.3, 0.7])), TWO, **kwargs), 0.3 * first + 0.7 * second)
    exact = an.european_price(50, 55, 2.0, 0.03, 0.0, 0.3)
    assert_agrees(price(European(55, 2.0, underlying=Single(1)), TWO, **kwargs), exact)


THREE = BlackScholes(
    [100, 80, 120], [0.25, 0.3, 0.2], rate=0.03, dividend=[0.02, 0.01, 0.03],
    correlation=[[1, 0.6, 0.5], [0.6, 1, 0.4], [0.5, 0.4, 1]],
)  # fmt: skip


@pytest.mark.parametrize("memory", [True, False])
def test_worst_of_autocall_against_an_independent_simulation(device, memory):
    times = np.arange(1, 13) / 4
    paths = bs_paths(THREE.spot, [0.25, 0.3, 0.2], 0.03, [0.02, 0.01, 0.03], THREE.correlation, times, 300_000, 4)
    worst = (paths / np.array(THREE.spot)).min(axis=2)
    ref, ref_error = mean_and_error(autocall_payoffs(worst, times, 0.03, 1.0, 0.7, 0.025, 0.6, 1.0, memory, 4))
    note = Autocall(3.0, 12, autocall_barrier=1.0, coupon_barrier=0.7, coupon=0.025, ki_barrier=0.6, memory=memory,
                    first_call=4)  # fmt: skip
    result = price(note, THREE, paths=N, seed=16, device=device)
    assert abs(result.price - ref) < 4 * hypot(result.std_error, ref_error)
    diagnostics = result.diagnostics
    assert diagnostics["autocall_probability"][:3] == [0.0, 0.0, 0.0]  # not callable before the fourth date
    assert 0 < sum(diagnostics["autocall_probability"]) < 1
    assert 1.0 <= diagnostics["expected_life"] <= 3.0


def test_autocall_with_daily_knock_in_is_worth_less(device):
    kwargs = dict(paths=1 << 17, seed=17, device=device)
    at_maturity = price(Autocall(2.0, 8, ki_monitoring="maturity"), THREE, **kwargs)
    daily = price(Autocall(2.0, 8, ki_monitoring="continuous"), THREE, **kwargs)
    assert daily.meta["steps"] == 504
    assert daily.price < at_maturity.price - 5 * hypot(daily.std_error, at_maturity.std_error)
    assert daily.diagnostics["knock_in_loss_probability"] > at_maturity.diagnostics["knock_in_loss_probability"]
