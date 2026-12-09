"""An independent NumPy simulator, written without looking at the C++ core's structure.

It keeps whole paths in memory and uses NumPy's own generator, so it shares neither code nor random numbers with
the engine. Tests compare the two statistically.
"""

import numpy as np


def bs_paths(spots, vols, rate, dividends, correlation, times, n_paths, seed):
    """Prices of shape (n_paths, len(times), n_assets) under flat-parameter Black-Scholes."""
    rng = np.random.default_rng(seed)
    spots, vols, dividends = map(np.asarray, (spots, vols, dividends))
    chol = np.linalg.cholesky(np.asarray(correlation))
    dts = np.diff(np.concatenate([[0.0], times]))
    log_s = np.tile(np.log(spots), (n_paths, 1))
    out = np.empty((n_paths, len(times), len(spots)))
    for j, dt in enumerate(dts):
        z = rng.standard_normal((n_paths, len(spots))) @ chol.T
        log_s += (rate - dividends - 0.5 * vols**2) * dt + vols * np.sqrt(dt) * z
        out[:, j] = np.exp(log_s)
    return out


def mean_and_error(samples):
    return float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(len(samples)))


def autocall_payoffs(levels, times, rate, autocall_barrier, coupon_barrier, coupon, ki_barrier, strike, memory,
                     first_call):  # fmt: skip
    """Discounted cash flows of a Phoenix note, one value per path; `levels` are performances on `times`."""
    n_paths, m = levels.shape
    alive = np.ones(n_paths, dtype=bool)
    missed = np.zeros(n_paths)
    pv = np.zeros(n_paths)
    for k, t in enumerate(times):
        df = np.exp(-rate * t)
        pays = alive & (levels[:, k] >= coupon_barrier)
        pv[pays] += df * coupon * (1.0 + (missed[pays] if memory else 0.0))
        missed[pays] = 0.0
        missed[alive & ~pays] += 1.0
        if first_call - 1 <= k < m - 1:
            called = alive & (levels[:, k] >= autocall_barrier)
            pv[called] += df
            alive &= ~called
    final = levels[:, -1]
    loss = alive & (final <= ki_barrier) & (final < strike)
    pv[alive & ~loss] += np.exp(-rate * times[-1])
    pv[loss] += np.exp(-rate * times[-1]) * final[loss] / strike
    return pv
