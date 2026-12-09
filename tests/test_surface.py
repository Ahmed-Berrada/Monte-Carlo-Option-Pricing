"""Volatility surfaces, Dupire local volatility and Heston calibration, on a synthetic market whose truth is known."""

import numpy as np
import pytest

from mcpricer import BlackScholes, European, LocalVol, price
from mcpricer import analytic as an

pytest.importorskip("scipy")

from mcpricer.calibration import SAMPLE_MARKET, calibrate_heston, fit_surface, load_quotes  # noqa: E402
from mcpricer.surface import SviSlice, VolSurface, dupire_surface, fit_svi  # noqa: E402

SPOT, RATE, DIVIDEND = SAMPLE_MARKET["spot"], SAMPLE_MARKET["rate"], SAMPLE_MARKET["dividend"]


@pytest.fixture(scope="module")
def quotes():
    return load_quotes()


@pytest.fixture(scope="module")
def surface(quotes):
    return fit_surface(quotes, SPOT, RATE, DIVIDEND)


def test_svi_derivatives_match_finite_differences():
    piece = SviSlice(0.01, 0.1, -0.4, 0.05, 0.2)
    k, h = np.linspace(-0.8, 0.8, 9), 1e-5
    np.testing.assert_allclose(piece.dw(k), (piece.w(k + h) - piece.w(k - h)) / (2 * h), rtol=1e-7)
    np.testing.assert_allclose(piece.d2w(k), (piece.dw(k + h) - piece.dw(k - h)) / (2 * h), rtol=1e-6)


def test_svi_fit_recovers_a_slice():
    truth = SviSlice(0.01, 0.1, -0.4, 0.05, 0.2)
    k = np.linspace(-0.5, 0.5, 15)
    fitted = fit_svi(k, truth.w(k))
    np.testing.assert_allclose(fitted.w(k), truth.w(k), atol=1e-7)


def test_a_flat_surface_gives_a_constant_local_volatility(device):
    flat = VolSurface((1.0,), (SviSlice(0.04, 1e-9, 0.0, 0.0, 0.1),))
    local = dupire_surface(flat, 100, 0.03, 0.01)
    np.testing.assert_allclose(local.sigma(0.5, np.linspace(-1, 1, 5)), 0.2, atol=1e-6)
    result = price(European(110, 1.0), LocalVol(100, local, rate=0.03, dividend=0.01), paths=1 << 19, seed=1,
                   device=device, antithetic=True)  # fmt: skip
    exact = an.european_price(100, 110, 1.0, 0.03, 0.01, 0.2)
    assert abs(result.price - exact) < 4 * result.std_error + 2e-3 * exact  # noise + Euler bias


def test_the_fitted_surface_reprices_the_quotes(quotes, surface):
    errors = []
    for quote in quotes:
        forward = SPOT * np.exp((RATE - DIVIDEND) * quote.maturity)
        errors.append(float(surface.implied_vol(np.log(quote.strike / forward), quote.maturity)) - quote.vol)
        assert abs(errors[-1]) <= quote.half_spread + 5e-4
    assert np.sqrt(np.mean(np.square(errors))) < 15e-4


def test_calendar_arbitrage_is_detected():
    crossing = VolSurface((1.0, 2.0), (SviSlice(0.05, 0.1, 0.0, 0.0, 0.2), SviSlice(0.04, 0.1, 0.0, 0.0, 0.2)))
    assert crossing.calendar_arbitrage() == pytest.approx(0.01)
    assert VolSurface((1.0, 2.0), (crossing.slices[1], crossing.slices[0])).calendar_arbitrage() == 0.0


def test_heston_calibration_finds_the_generating_parameters(quotes):
    fit = calibrate_heston(quotes, SPOT, RATE, DIVIDEND)
    model = fit.model
    # The quotes carry noise inside their spread, so the parameters come back close, not exact. kappa is the
    # least identified: a faster reversion to a slightly different level fits almost as well.
    assert model.v0[0] == pytest.approx(0.045, rel=0.05)
    assert model.theta[0] == pytest.approx(0.06, rel=0.05)
    assert model.xi[0] == pytest.approx(0.65, rel=0.10)
    assert model.rho[0] == pytest.approx(-0.72, abs=0.03)
    assert model.kappa[0] == pytest.approx(1.8, rel=0.20)
    assert fit.inside_spread == 1.0
    assert fit.rmse < 2e-3
    assert fit.feller < 1.0


@pytest.mark.parametrize("moneyness", [-1.0, 0.0, 1.0])
def test_local_volatility_reprices_the_smile(device, surface, moneyness):
    """Dupire's promise: simulated under the local volatility, vanillas come back at the surface's volatilities."""
    maturity = 1.0
    forward, discount = SPOT * np.exp((RATE - DIVIDEND) * maturity), np.exp(-RATE * maturity)
    strike = forward * np.exp(moneyness * 0.22)
    kind = "call" if strike >= forward else "put"
    target = float(surface.implied_vol(np.log(strike / forward), maturity))
    model = LocalVol(SPOT, dupire_surface(surface, SPOT, RATE, DIVIDEND), rate=RATE, dividend=DIVIDEND)
    result = price(European(strike, maturity, kind), model, paths=1 << 19, seed=3, device=device, steps_per_year=200,
                   antithetic=True)  # fmt: skip
    implied = an.implied_vol(result.price, forward, strike, maturity, discount, kind)
    noise = 4 * result.std_error / an.european_greeks(SPOT, strike, maturity, RATE, DIVIDEND, target, kind).vega
    assert abs(implied - target) < noise + 10e-4  # ten basis points of volatility for the Euler step


def test_local_volatility_bumps(device, surface):
    model = LocalVol(SPOT, dupire_surface(surface, SPOT, RATE, DIVIDEND), rate=RATE, dividend=DIVIDEND)
    result = price(European(100, 1.0), model, paths=1 << 17, seed=4, device=device, steps_per_year=100, greeks=True)
    reference = an.european_greeks(SPOT, 100, 1.0, RATE, DIVIDEND, 0.2)
    assert result.greeks.vega.value == pytest.approx(reference.vega, rel=0.15)  # parallel shift of the surface
    assert 0.3 < result.greeks.delta[0].value < 0.8


def test_black_scholes_is_the_flat_case_of_everything(device):
    result = price(European(100, 1.0), BlackScholes(100, 0.2), paths=1 << 17, seed=5, device=device)
    assert abs(result.price - an.european_price(100, 100, 1.0, vol=0.2)) < 4 * result.std_error
