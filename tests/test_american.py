"""Longstaff-Schwartz against a binomial tree that exercises on the same dates."""

import pytest

from mcpricer import American, BlackScholes, price_american
from mcpricer import analytic as an

MODEL = BlackScholes(100, 0.25, rate=0.05, dividend=0.02)


def test_the_tree_converges_to_black_scholes_without_exercise():
    tree = an.binomial_price(100, 100, 1.0, 0.05, 0.02, 0.25, "put", steps=2000, exercise_every=None)
    assert tree == pytest.approx(an.european_price(100, 100, 1.0, 0.05, 0.02, 0.25, "put"), abs=2e-3)


@pytest.mark.parametrize("strike", [100, 110])
def test_american_put_is_a_tight_lower_bound(device, strike):
    tree = an.binomial_price(100, strike, 1.0, 0.05, 0.02, 0.25, "put", steps=1000, exercise_every=20)
    european = an.european_price(100, strike, 1.0, 0.05, 0.02, 0.25, "put")
    result = price_american(American(strike, 1.0, "put", exercise=50), MODEL, paths=1 << 17, seed=3, device=device)
    assert result.meta["bound"] == "lower"
    assert result.price < tree + 3 * result.std_error  # a lower bound, up to its own noise
    assert result.price > tree * 0.99  # and a tight one
    assert result.price > european + 3 * result.std_error  # the right to exercise early has a value
    assert 0.2 < result.diagnostics["early_exercise_probability"] < 0.9


def test_one_exercise_date_is_the_european_option(device):
    result = price_american(American(100, 1.0, "put", exercise=1), MODEL, paths=1 << 17, seed=4, device=device)
    exact = an.european_price(100, 100, 1.0, 0.05, 0.02, 0.25, "put")
    assert abs(result.price - exact) < 4 * result.std_error
    assert result.diagnostics["early_exercise_probability"] == 0.0


def test_price_refuses_to_treat_an_american_option_as_european():
    from mcpricer import price

    with pytest.raises(ValueError, match="price_american"):
        price(American(100, 1.0), MODEL, paths=1000, device="cpu")


def test_last_exercise_date_must_be_the_maturity():
    with pytest.raises(ValueError, match="maturity"):
        American(100, 1.0, exercise=(0.25, 0.5)).spec()
