"""Heston prices by Fourier inversion: the reference the Heston simulation is checked against, and the fast
pricer a calibration needs.

Uses Lewis's (2001) single-integral formula with the characteristic function written as in Albrecher, Mayer,
Schoutens and Tistaert (2007), whose branch of the complex logarithm stays continuous for long maturities.
"""

from functools import lru_cache

import numpy as np

from .curves import as_curve

_PANELS = 200
_NODES = 16
_U_MAX = 400.0


@lru_cache(maxsize=1)
def _quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and weights on [0, _U_MAX]."""
    x, w = np.polynomial.legendre.leggauss(_NODES)
    edges = np.linspace(0.0, _U_MAX, _PANELS + 1)
    half = 0.5 * np.diff(edges)[:, None]
    mid = 0.5 * (edges[:-1] + edges[1:])[:, None]
    return (mid + half * x).ravel(), (half * w).ravel()


def characteristic_function(u: np.ndarray, maturity: float, v0: float, kappa: float, theta: float, xi: float,
                            rho: float) -> np.ndarray:  # fmt: skip
    """E[exp(i u X)] where X = ln(S_T / F) is the log-return in excess of the forward."""
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (iu + u * u))
    g = (b - d) / (b + d)
    decay = np.exp(-d * maturity)
    c = kappa * theta / (xi * xi) * ((b - d) * maturity - 2.0 * np.log((1.0 - g * decay) / (1.0 - g)))
    dd = (b - d) / (xi * xi) * (1.0 - decay) / (1.0 - g * decay)
    return np.exp(c + dd * v0)


def heston_price(spot: float, strike, maturity: float, v0: float, kappa: float, theta: float, xi: float,
                 rho: float, rate=0.0, dividend=0.0, kind: str = "call"):  # fmt: skip
    """European option price under Heston. `strike` may be an array; the result has its shape."""
    r, q = as_curve(rate), as_curve(dividend)
    discount = r.discount(maturity)
    forward = spot * q.discount(maturity) / discount
    strikes = np.atleast_1d(np.asarray(strike, dtype=float))
    k = np.log(forward / strikes)[:, None]
    u, w = _quadrature()
    phi = characteristic_function(u - 0.5j, maturity, v0, kappa, theta, xi, rho)
    integrand = np.real(np.exp(1j * u * k) * phi) / (u * u + 0.25)
    call = discount * (forward - np.sqrt(forward * strikes) / np.pi * (integrand @ w))
    value = call if kind == "call" else call - discount * (forward - strikes)
    return value if np.ndim(strike) else float(value[0])
