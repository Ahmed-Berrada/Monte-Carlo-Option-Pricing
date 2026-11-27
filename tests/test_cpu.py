from dataclasses import replace

import numpy as np
import pytest

from mcpricer import Option, black_scholes_price, price_loop, price_numpy
from mcpricer.estimate import RunningStats, sample_plan

CALL = Option(spot=100.0, strike=105.0, rate=0.05, volatility=0.2, maturity=1.0)
PUT = replace(CALL, kind="put")


@pytest.mark.parametrize("option", [CALL, PUT], ids=["call", "put"])
@pytest.mark.parametrize("antithetic", [False, True], ids=["plain", "antithetic"])
def test_numpy_estimate_brackets_the_exact_price(option, antithetic):
    # Fixed seeds make this deterministic. Over 20 seeds a correct 95 % interval misses about once;
    # a biased estimator (wrong drift, wrong discount) misses nearly every time.
    exact = black_scholes_price(option)
    hits = sum(
        price_numpy(option, 200_000, seed, antithetic=antithetic).contains(exact) for seed in range(20)
    )
    assert hits >= 17


def test_loop_brackets_the_exact_price():
    estimate = price_loop(CALL, 40_000, seed=3)
    assert estimate.contains(black_scholes_price(CALL))
    assert estimate.paths == 40_000


def test_loop_and_numpy_agree_on_the_same_draws():
    # Both consume the same generator stream, so they must agree to rounding, not just statistically.
    loop = price_loop(CALL, 5_000, seed=11)
    vectorised = price_numpy(CALL, 5_000, seed=11)
    assert loop.price == pytest.approx(vectorised.price, rel=1e-12)
    assert loop.std_error == pytest.approx(vectorised.std_error, rel=1e-9)


def test_error_shrinks_like_one_over_root_n():
    small = price_numpy(CALL, 100_000, seed=5)
    large = price_numpy(CALL, 1_600_000, seed=5)
    assert small.std_error / large.std_error == pytest.approx(4.0, rel=0.05)


def test_antithetic_narrows_the_interval_at_equal_paths():
    plain = price_numpy(CALL, 1_000_000, seed=7)
    antithetic = price_numpy(CALL, 1_000_000, seed=7, antithetic=True)
    assert antithetic.paths == plain.paths
    assert antithetic.std_error < 0.85 * plain.std_error


def test_chunking_does_not_change_the_result():
    whole = price_numpy(CALL, 100_000, seed=9)
    chunked = price_numpy(CALL, 100_000, seed=9, chunk=7_777)
    assert chunked.price == pytest.approx(whole.price, rel=1e-12)
    assert chunked.std_error == pytest.approx(whole.std_error, rel=1e-9)


def test_same_seed_same_result():
    assert price_numpy(CALL, 50_000, seed=1) == price_numpy(CALL, 50_000, seed=1)
    assert price_numpy(CALL, 50_000, seed=1) != price_numpy(CALL, 50_000, seed=2)


def test_running_stats_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, 10_000)
    stats = RunningStats()
    for part in np.array_split(x, 7):
        stats.add(float(part.sum()), float(np.square(part).sum()), part.size)
    estimate = stats.estimate(x.size)
    assert estimate.price == pytest.approx(x.mean(), rel=1e-12)
    assert estimate.std_error == pytest.approx(x.std(ddof=1) / np.sqrt(x.size), rel=1e-9)


def test_sample_plan():
    assert sample_plan(10, False, 4) == (10, [4, 4, 2])
    assert sample_plan(10, True, 4) == (5, [4, 1])
    assert sample_plan(8, False, 4) == (8, [4, 4])


@pytest.mark.parametrize("paths,antithetic,chunk", [(1, False, 4), (7, True, 4), (8, False, 0)])
def test_rejects_invalid_plans(paths, antithetic, chunk):
    with pytest.raises(ValueError):
        sample_plan(paths, antithetic, chunk)
