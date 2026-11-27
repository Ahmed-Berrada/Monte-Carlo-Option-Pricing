"""Black-Scholes closed form: the exact price every simulation in this package is checked against."""

from math import erf, exp, log, sqrt

from .option import Option


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black_scholes_price(option: Option) -> float:
    """Exact price of a European call or put."""
    s, k, r, sigma, t = option.spot, option.strike, option.rate, option.volatility, option.maturity
    d1 = (log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    if option.kind == "call":
        return s * _norm_cdf(d1) - k * exp(-r * t) * _norm_cdf(d2)
    return k * exp(-r * t) * _norm_cdf(-d2) - s * _norm_cdf(-d1)
