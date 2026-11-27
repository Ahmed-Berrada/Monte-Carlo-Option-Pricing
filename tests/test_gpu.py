"""GPU backends.

The Numba kernel also runs under Numba's CUDA simulator (NUMBA_ENABLE_CUDASIM=1), which executes the kernel
on the CPU; CI uses that. The CuPy backend needs a real CUDA device and is skipped without one.
"""

from dataclasses import replace

import pytest

from mcpricer import Option, black_scholes_price

CALL = Option(spot=100.0, strike=105.0, rate=0.05, volatility=0.2, maturity=1.0)


def _numba_cuda_usable() -> bool:
    try:
        from numba import cuda

        return bool(cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _cupy_usable() -> bool:
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


needs_numba_cuda = pytest.mark.skipif(not _numba_cuda_usable(), reason="no CUDA device or simulator")
needs_cupy = pytest.mark.skipif(not _cupy_usable(), reason="CuPy with a CUDA device is not available")


@needs_numba_cuda
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("antithetic", [False, True], ids=["plain", "antithetic"])
def test_numba_kernel_brackets_the_exact_price(kind, antithetic):
    from mcpricer.gpu import price_numba_cuda

    option = replace(CALL, kind=kind)
    exact = black_scholes_price(option)
    # Small on purpose: the simulator runs the kernel in the Python interpreter.
    seeds = range(1, 6)
    hits = sum(
        price_numba_cuda(option, 6_000, seed, antithetic=antithetic, threads=16).contains(exact)
        for seed in seeds
    )
    assert hits >= 4


@needs_numba_cuda
def test_numba_kernel_simulates_exactly_the_requested_paths():
    from mcpricer.gpu import price_numba_cuda

    # 3,007 paths over 32 threads does not divide evenly: the remainder must not be dropped.
    estimate = price_numba_cuda(CALL, 3_007, seed=4, threads=32)
    assert estimate.paths == 3_007
    assert price_numba_cuda(CALL, 3_007, seed=4, threads=32) == estimate


@needs_numba_cuda
def test_numba_kernel_with_more_threads_than_paths():
    from mcpricer.gpu import price_numba_cuda

    assert price_numba_cuda(CALL, 10, seed=1, threads=64).paths == 10


@needs_cupy
@pytest.mark.gpu
@pytest.mark.parametrize("antithetic", [False, True], ids=["plain", "antithetic"])
def test_cupy_brackets_the_exact_price(antithetic):
    from mcpricer.gpu import price_cupy

    exact = black_scholes_price(CALL)
    hits = sum(price_cupy(CALL, 1_000_000, seed, antithetic=antithetic).contains(exact) for seed in range(20))
    assert hits >= 17
