"""The independent reference for a product under a model, when one exists.

`price` never calls this: it is what the user interface, the command line and the validation report put next to
a simulated price to say whether the two agree.
"""

from dataclasses import dataclass

from . import analytic
from .american import American
from .engine.layout import Agg
from .heston import heston_price
from .models import BlackScholes, Heston, Model
from .products import Asian, Barrier, Digital, European, Forward, Lookback


@dataclass(frozen=True)
class Reference:
    value: float
    method: str
    exact: bool = True
    """False when the reference is itself a numerical method with its own (small) error."""


def _flat(curve) -> float | None:
    return curve.values[0] if len(curve.values) == 1 else None


def reference_price(product, model: Model) -> Reference | None:
    """A price for `product` computed without simulation, or None when no closed form applies."""
    und = getattr(product, "underlying", None)
    if und is None or und.agg != Agg.SINGLE or model.n_assets != 1 or und.relative:
        return None
    spot, rate, dividend = model.spot[0], model.rate, model.dividend[0]
    notional = product.notional

    if isinstance(model, Heston):
        if isinstance(product, European):
            value = heston_price(spot, product.strike, product.maturity, model.v0[0], model.kappa[0], model.theta[0],
                                 model.xi[0], model.rho[0], rate, dividend, product.kind)  # fmt: skip
            return Reference(notional * value, "Fourier inversion (Lewis)")
        if isinstance(product, Forward):
            value = rate.discount(product.maturity) * (model.forward(0, product.maturity) - product.strike)
            return Reference(notional * value, "forward price")
        return None
    if not isinstance(model, BlackScholes):
        return None

    vol = model.vol[0]
    t = product.maturity
    if isinstance(product, European):
        value = analytic.european_price(spot, product.strike, t, rate, dividend, vol, product.kind)
        return Reference(notional * value, "Black-Scholes")
    if isinstance(product, Forward):
        return Reference(notional * rate.discount(t) * (model.forward(0, t) - product.strike), "forward price")
    if isinstance(product, Digital):
        value = analytic.digital_price(spot, product.strike, t, rate, dividend, vol, product.kind, product.cash)
        return Reference(notional * value, "Black-Scholes digital")
    if isinstance(product, Asian) and product.average == "geometric":
        times = product.spec().average_times
        value = analytic.geometric_asian_price(spot, product.strike, times, rate, dividend, vol, t, product.kind)
        return Reference(notional * value, "geometric average (lognormal)")

    r, q, sigma = _flat(rate), _flat(dividend), _flat(vol)
    if r is None or q is None or sigma is None:
        return None
    if isinstance(product, Barrier) and product.monitoring == "continuous":
        value = analytic.barrier_price(spot, product.strike, t, product.barrier, product.direction, r, q, sigma,
                                       product.kind, product.rebate)  # fmt: skip
        return Reference(notional * value, "Reiner-Rubinstein")
    if isinstance(product, Lookback) and product.monitoring == "continuous" and abs(r - q) > 1e-9:
        value = analytic.lookback_price(spot, t, r, q, sigma, product.kind, product.strike)
        name = "Goldman-Sosin-Gatto" if product.strike is None else "Conze-Viswanathan"
        return Reference(notional * value, name)
    if isinstance(product, American):
        dates = len(product.spec().obs_times)
        per_date = max(1, 2000 // dates)
        value = analytic.binomial_price(spot, product.strike, t, r, q, sigma, product.kind, dates * per_date, per_date)
        return Reference(notional * value, f"binomial tree, {dates * per_date:,} steps", exact=False)
    return None
