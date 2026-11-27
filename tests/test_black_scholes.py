from dataclasses import replace
from math import exp

import pytest

from mcpricer import Option, black_scholes_price

ATM = Option(spot=100.0, strike=100.0, rate=0.05, volatility=0.2, maturity=1.0)
NOTEBOOK = replace(ATM, strike=105.0)  # the contract priced in the notebook


def test_known_values():
    # Hull, Options, Futures, and Other Derivatives: S=K=100, r=5 %, sigma=20 %, T=1.
    assert black_scholes_price(ATM) == pytest.approx(10.4506, abs=5e-5)
    assert black_scholes_price(replace(ATM, kind="put")) == pytest.approx(5.5735, abs=5e-5)
    assert black_scholes_price(NOTEBOOK) == pytest.approx(8.0214, abs=5e-5)


@pytest.mark.parametrize("strike", [60.0, 95.0, 100.0, 105.0, 160.0])
def test_put_call_parity(strike):
    call = replace(ATM, strike=strike)
    put = replace(call, kind="put")
    parity = call.spot - strike * exp(-call.rate * call.maturity)
    assert black_scholes_price(call) - black_scholes_price(put) == pytest.approx(parity, abs=1e-10)


def test_price_bounds():
    # A call is worth at least its discounted intrinsic value and at most the spot.
    for strike in (50.0, 100.0, 150.0):
        option = replace(ATM, strike=strike)
        price = black_scholes_price(option)
        assert max(option.spot - strike * exp(-option.rate * option.maturity), 0.0) <= price <= option.spot


@pytest.mark.parametrize(
    "field,value", [("spot", 0.0), ("strike", -1.0), ("volatility", 0.0), ("maturity", 0.0)]
)
def test_rejects_invalid_contracts(field, value):
    with pytest.raises(ValueError):
        replace(ATM, **{field: value})
