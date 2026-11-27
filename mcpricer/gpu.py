"""GPU backends: CuPy (array operations on the device) and a hand-written Numba CUDA kernel.

CuPy and Numba are imported only when a GPU function is called, so the package works on machines without CUDA.
"""

from math import exp, sqrt

import numpy as np

from .cpu import DEFAULT_CHUNK
from .estimate import Estimate, RunningStats, discounted_payoffs, sample_plan
from .option import Option

DEFAULT_THREADS = 1 << 16


def price_cupy(
    option: Option, paths: int, seed: int = 0, *, antithetic: bool = False, chunk: int = DEFAULT_CHUNK
) -> Estimate:
    """Same expression as `price_numpy`, evaluated on the GPU. Random numbers are generated on the device."""
    import cupy as cp

    _, sizes = sample_plan(paths, antithetic, chunk)
    rng = cp.random.default_rng(seed)
    stats = RunningStats()
    for size in sizes:
        z = rng.standard_normal(size)
        samples = discounted_payoffs(cp, option, z)
        if antithetic:
            samples = 0.5 * (samples + discounted_payoffs(cp, option, -z))
        # float() copies one scalar back to the host, which also waits for the device to finish.
        stats.add(float(samples.sum()), float(cp.square(samples).sum()), size)
    return stats.estimate(paths)


def price_numba_cuda(
    option: Option, paths: int, seed: int = 0, *, antithetic: bool = False, threads: int = DEFAULT_THREADS
) -> Estimate:
    """One CUDA thread per stream of paths.

    Each thread owns an independent xoroshiro128+ generator, simulates its share of the paths and keeps two
    running sums, so only `2 * threads` numbers travel back to the host however many paths are simulated.
    """
    from numba import cuda
    from numba.cuda.random import create_xoroshiro128p_states

    from ._cuda_kernel import simulate

    samples, _ = sample_plan(paths, antithetic, chunk=max(paths, 1))
    threads = max(1, min(threads, samples))
    counts = np.full(threads, samples // threads, dtype=np.int64)
    counts[: samples % threads] += 1

    rng_states = create_xoroshiro128p_states(threads, seed=seed)
    sums = cuda.device_array(threads, dtype=np.float64)
    sums_sq = cuda.device_array(threads, dtype=np.float64)

    per_block = 256
    blocks = (threads + per_block - 1) // per_block
    simulate[blocks, per_block](
        rng_states,
        cuda.to_device(counts),
        option.spot,
        option.strike,
        (option.rate - 0.5 * option.volatility**2) * option.maturity,
        option.volatility * sqrt(option.maturity),
        exp(-option.rate * option.maturity),
        1.0 if option.kind == "call" else -1.0,
        antithetic,
        sums,
        sums_sq,
    )
    cuda.synchronize()

    stats = RunningStats()
    stats.add(float(sums.copy_to_host().sum()), float(sums_sq.copy_to_host().sum()), samples)
    return stats.estimate(paths)


def cuda_device_name() -> str | None:
    """Name of the CUDA device Numba or CuPy would use, or None when there is none."""
    try:
        from numba import cuda

        if cuda.is_available():
            name = cuda.get_current_device().name
            return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:  # noqa: BLE001 - any failure here means "no usable device"
        pass
    try:
        import cupy as cp

        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        name = props["name"]
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:  # noqa: BLE001
        return None
