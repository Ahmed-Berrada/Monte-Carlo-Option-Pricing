"""Heston: the Fourier pricer against published values and limits, then the simulation against the Fourier pricer."""

import numpy as np
import pytest
from conftest import assert_agrees

from mcpricer import European, Heston, price
from mcpricer import analytic as an
from mcpricer.heston import heston_price

MILD = (0.04, 1.5, 0.06, 0.5, -0.7)
HARD = (0.04, 0.5, 0.04, 1.0, -0.9)
"""2 kappa theta = 0.04 is far below xi^2 = 1: the Feller condition fails and the variance sits at zero often."""


def test_fourier_price_matches_broadie_and_kaya():
    # Broadie and Kaya (2006), table 1: exact price 6.8061.
    value = heston_price(100, 100, 1.0, 0.010201, 6.21, 0.019, 0.61, -0.70, rate=0.0319)
    assert value == pytest.approx(6.8061, abs=1e-4)


def test_fourier_price_reduces_to_black_scholes_without_vol_of_vol():
    value = heston_price(100, 105, 1.0, 0.04, 1.0, 0.04, 1e-4, 0.0, rate=0.05)
    assert value == pytest.approx(an.european_price(100, 105, 1.0, 0.05, 0.0, 0.2), abs=1e-6)


def test_fourier_price_satisfies_put_call_parity():
    strikes = np.array([70.0, 100.0, 140.0])
    args = (100, strikes, 2.0, *MILD)
    calls = heston_price(*args, rate=0.03, dividend=0.01)
    puts = heston_price(*args, rate=0.03, dividend=0.01, kind="put")
    forward_value = 100 * np.exp(-0.01 * 2) - strikes * np.exp(-0.03 * 2)
    np.testing.assert_allclose(calls - puts, forward_value, atol=1e-10)
    assert np.all(np.diff(calls) < 0)


def test_implied_vol_inverts_black():
    price_ = an.black_price(100, 120, 0.3**2 * 2, 0.95)
    assert an.implied_vol(price_, 100, 120, 2.0, 0.95) == pytest.approx(0.3, abs=1e-9)
    assert np.isnan(an.implied_vol(0.0, 100, 120, 2.0, 0.95))


@pytest.mark.parametrize(("parameters", "maturity"), [(MILD, 1.0), (HARD, 3.0)], ids=["mild", "feller-violated"])
@pytest.mark.parametrize("strike", [70, 100, 130])
def test_simulation_matches_the_fourier_price(device, parameters, maturity, strike):
    model = Heston(100, *parameters, rate=0.03, dividend=0.01)
    exact = heston_price(100, strike, maturity, *parameters, rate=0.03, dividend=0.01)
    result = price(European(strike, maturity), model, paths=1 << 19, seed=5, device=device, antithetic=True)
    assert result.meta["steps"] == round(52 * maturity)
    assert_agrees(result, exact)
    # In volatility terms the scheme's bias plus the noise stays within a few basis points.
    forward, discount = model.forward(0, maturity), model.rate.discount(maturity)
    gap = an.implied_vol(result.price, forward, strike, maturity, discount) - an.implied_vol(
        exact, forward, strike, maturity, discount
    )
    assert abs(gap) < 15e-4
