"""Closed-form prices: the independent references the simulation is checked against.

All of them assume Black-Scholes dynamics. Functions that take curves accept term structures of rates, dividend
yields and volatilities; the barrier and lookback formulas need flat parameters.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import erf, exp, log, sqrt

from .curves import Curve, as_curve


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * 3.141592653589793)


def black_price(forward: float, strike: float, total_variance: float, discount: float, kind: str = "call") -> float:
    """Black's formula on a forward: the price of a European option on a lognormal terminal value."""
    if total_variance <= 0:
        intrinsic = forward - strike if kind == "call" else strike - forward
        return discount * max(intrinsic, 0.0)
    root = sqrt(total_variance)
    d1 = (log(forward / strike) + 0.5 * total_variance) / root
    d2 = d1 - root
    if kind == "call":
        return discount * (forward * norm_cdf(d1) - strike * norm_cdf(d2))
    return discount * (strike * norm_cdf(-d2) - forward * norm_cdf(-d1))


def _market(spot, maturity, rate, dividend, vol) -> tuple[float, float, float]:
    """Forward, total variance and discount factor at `maturity`."""
    r, q, sigma = as_curve(rate), as_curve(dividend), as_curve(vol)
    discount = r.discount(maturity)
    forward = spot * q.discount(maturity) / discount
    return forward, sigma.integral_sq(0.0, maturity), discount


def european_price(spot, strike, maturity, rate=0.0, dividend=0.0, vol=0.2, kind="call") -> float:
    forward, variance, discount = _market(spot, maturity, rate, dividend, vol)
    return black_price(forward, strike, variance, discount, kind)


def digital_price(spot, strike, maturity, rate=0.0, dividend=0.0, vol=0.2, kind="call", cash=1.0) -> float:
    """Cash-or-nothing option."""
    forward, variance, discount = _market(spot, maturity, rate, dividend, vol)
    d2 = (log(forward / strike) - 0.5 * variance) / sqrt(variance)
    return cash * discount * norm_cdf(d2 if kind == "call" else -d2)


@dataclass(frozen=True)
class Greeks:
    """Sensitivities per unit: delta and gamma per unit of spot, vega per 1.00 of volatility, rho per 1.00 of rate."""

    delta: float
    gamma: float
    vega: float
    rho: float


def european_greeks(spot, strike, maturity, rate=0.0, dividend=0.0, vol=0.2, kind="call") -> Greeks:
    """Black-Scholes sensitivities with flat rate, dividend yield and volatility."""
    root = vol * sqrt(maturity)
    d1 = (log(spot / strike) + (rate - dividend + 0.5 * vol * vol) * maturity) / root
    d2 = d1 - root
    carry, discount = exp(-dividend * maturity), exp(-rate * maturity)
    sign = 1.0 if kind == "call" else -1.0
    return Greeks(
        delta=sign * carry * norm_cdf(sign * d1),
        gamma=carry * norm_pdf(d1) / (spot * root),
        vega=spot * carry * norm_pdf(d1) * sqrt(maturity),
        rho=sign * strike * maturity * discount * norm_cdf(sign * d2),
    )


def geometric_asian_price(
    spot: float, strike: float, times: Sequence[float], rate=0.0, dividend=0.0, vol=0.2,
    maturity: float | None = None, kind: str = "call",
) -> float:  # fmt: skip
    """Option on the geometric average of the price at `times`, paid at `maturity` (default: the last date).

    The logarithm of the geometric average of a geometric Brownian motion is Gaussian, so the price is exact.
    """
    r, q, sigma = as_curve(rate), as_curve(dividend), as_curve(vol)
    m = len(times)
    pay = times[-1] if maturity is None else maturity
    mean = log(spot) + sum(r.integral(0, t) - q.integral(0, t) - 0.5 * sigma.integral_sq(0, t) for t in times) / m
    variance = sum(sigma.integral_sq(0, min(a, b)) for a in times for b in times) / (m * m)
    forward = exp(mean + 0.5 * variance)
    return black_price(forward, strike, variance, r.discount(pay), kind)


def barrier_price(
    spot: float, strike: float, maturity: float, barrier: float, direction: str, rate: float = 0.0,
    dividend: float = 0.0, vol: float = 0.2, kind: str = "call", rebate: float = 0.0,
) -> float:  # fmt: skip
    """Continuously monitored single-barrier option (Reiner and Rubinstein 1991).

    The rebate is paid at maturity: for an out option when it was knocked out, for an in option when it was never
    activated.
    """
    up = direction.startswith("up")
    knock_in = direction.endswith("in")
    vanilla = european_price(spot, strike, maturity, rate, dividend, vol, kind)
    discount = exp(-rate * maturity)
    if up and spot >= barrier or not up and spot <= barrier:  # already touched
        return vanilla if knock_in else rebate * discount

    b = rate - dividend
    root = vol * sqrt(maturity)
    mu = (b - 0.5 * vol * vol) / (vol * vol)
    phi = 1.0 if kind == "call" else -1.0
    eta = -1.0 if up else 1.0
    carry = exp((b - rate) * maturity)
    ratio = barrier / spot
    x1 = log(spot / strike) / root + (1 + mu) * root
    x2 = log(spot / barrier) / root + (1 + mu) * root
    y1 = log(barrier * barrier / (spot * strike)) / root + (1 + mu) * root
    y2 = log(barrier / spot) / root + (1 + mu) * root

    a = phi * spot * carry * norm_cdf(phi * x1) - phi * strike * discount * norm_cdf(phi * x1 - phi * root)
    bb = phi * spot * carry * norm_cdf(phi * x2) - phi * strike * discount * norm_cdf(phi * x2 - phi * root)
    c = phi * spot * carry * ratio ** (2 * (mu + 1)) * norm_cdf(eta * y1) - phi * strike * discount * ratio ** (
        2 * mu
    ) * norm_cdf(eta * y1 - eta * root)
    d = phi * spot * carry * ratio ** (2 * (mu + 1)) * norm_cdf(eta * y2) - phi * strike * discount * ratio ** (
        2 * mu
    ) * norm_cdf(eta * y2 - eta * root)
    # Discounted probability that the barrier is never touched.
    untouched = discount * (norm_cdf(eta * x2 - eta * root) - ratio ** (2 * mu) * norm_cdf(eta * y2 - eta * root))

    above = strike > barrier
    if kind == "call":
        knocked_in = (c if above else a - bb + d) if not up else (a if above else bb - c + d)
    else:
        knocked_in = (bb - c + d if above else a) if not up else (a - bb + d if above else c)
    if knock_in:
        return knocked_in + rebate * untouched
    return vanilla - knocked_in + rebate * (discount - untouched)


def lookback_price(
    spot: float, maturity: float, rate: float = 0.0, dividend: float = 0.0, vol: float = 0.2, kind: str = "call",
    strike: float | None = None,
) -> float:  # fmt: skip
    """Continuously monitored lookback option whose extremum starts at the spot.

    Floating strike when `strike` is None (Goldman, Sosin and Gatto 1979), else fixed strike (Conze and
    Viswanathan 1991). Needs rate != dividend.
    """
    b = rate - dividend
    if abs(b) < 1e-12:
        raise ValueError("the lookback formula needs rate != dividend")
    root = vol * sqrt(maturity)
    discount, carry = exp(-rate * maturity), exp((b - rate) * maturity)
    k = vol * vol / (2 * b)
    shift = 2 * b * sqrt(maturity) / vol
    power = -2 * b / (vol * vol)

    def d_of(level: float) -> float:
        return (log(spot / level) + (b + 0.5 * vol * vol) * maturity) / root

    if strike is None:
        d1 = d_of(spot)
        if kind == "call":
            return (
                spot * carry * norm_cdf(d1) - spot * discount * norm_cdf(d1 - root)
                + spot * discount * k * (norm_cdf(-d1 + shift) - exp(b * maturity) * norm_cdf(-d1))
            )  # fmt: skip
        return (
            spot * discount * norm_cdf(-d1 + root) - spot * carry * norm_cdf(-d1)
            + spot * discount * k * (-norm_cdf(d1 - shift) + exp(b * maturity) * norm_cdf(d1))
        )  # fmt: skip
    if kind == "call":
        level = max(strike, spot)
        d1 = d_of(level)
        return (
            discount * max(spot - strike, 0.0) + spot * carry * norm_cdf(d1) - level * discount * norm_cdf(d1 - root)
            + spot * discount * k * (-((spot / level) ** power) * norm_cdf(d1 - shift)
                                     + exp(b * maturity) * norm_cdf(d1))
        )  # fmt: skip
    level = min(strike, spot)
    d1 = d_of(level)
    return (
        discount * max(strike - spot, 0.0) - spot * carry * norm_cdf(-d1) + level * discount * norm_cdf(-d1 + root)
        + spot * discount * k * ((spot / level) ** power * norm_cdf(-d1 + shift) - exp(b * maturity) * norm_cdf(-d1))
    )  # fmt: skip


def binomial_price(
    spot: float, strike: float, maturity: float, rate: float = 0.0, dividend: float = 0.0, vol: float = 0.2,
    kind: str = "put", steps: int = 2000, exercise_every: int | None = 1,
) -> float:  # fmt: skip
    """Cox-Ross-Rubinstein tree. Exercise is allowed every `exercise_every` steps (None: European).

    With `steps` a multiple of the number of exercise dates, this prices the Bermudan option the simulation
    exercises, on a method that shares nothing with it.
    """
    dt = maturity / steps
    up = exp(vol * sqrt(dt))
    growth = exp((rate - dividend) * dt)
    p = (growth - 1 / up) / (up - 1 / up)
    if not 0 < p < 1:
        raise ValueError("too few steps for these parameters")
    discount = exp(-rate * dt)
    sign = 1.0 if kind == "call" else -1.0
    values = [max(sign * (spot * up ** (2 * j - steps) - strike), 0.0) for j in range(steps + 1)]
    for n in range(steps - 1, -1, -1):
        values = [discount * (p * values[j + 1] + (1 - p) * values[j]) for j in range(n + 1)]
        if exercise_every is not None and n % exercise_every == 0 and n > 0:
            values = [max(v, sign * (spot * up ** (2 * j - n) - strike)) for j, v in enumerate(values)]
    return values[0]


def implied_vol(price: float, forward: float, strike: float, maturity: float, discount: float = 1.0,
                kind: str = "call") -> float:  # fmt: skip
    """The Black volatility that reproduces `price`, by bisection. NaN when the price admits none."""
    intrinsic = discount * max(forward - strike if kind == "call" else strike - forward, 0.0)
    upper = discount * (forward if kind == "call" else strike)
    if not intrinsic < price < upper:
        return float("nan")
    lo, hi = 1e-6, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if black_price(forward, strike, mid * mid * maturity, discount, kind) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


__all__ = [
    "Curve", "Greeks", "barrier_price", "binomial_price", "black_price", "digital_price", "european_greeks",
    "european_price",
    "geometric_asian_price", "implied_vol", "lookback_price", "norm_cdf", "norm_pdf",
]  # fmt: skip
