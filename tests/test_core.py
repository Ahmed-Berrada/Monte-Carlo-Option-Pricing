"""The building blocks of the C++ core, checked against published values and against each other."""

import ctypes
from math import erf, sqrt

import numpy as np
import pytest

from mcpricer import Autocall, BlackScholes, Heston
from mcpricer.engine import layout
from mcpricer.engine.build import build
from mcpricer.engine.compile import host_library
from mcpricer.engine.layout import Rng
from mcpricer.engine.run import _Runner, gpu_available, sobol_directions
from mcpricer.products import ProductSpec, resolve_underlying


@pytest.fixture(scope="module")
def lib():
    return host_library()


# Known-answer tests of Philox4x32-10 from Random123's kat_vectors.
@pytest.mark.parametrize(
    ("counter", "key", "expected"),
    [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
)
def test_philox_matches_the_published_vectors(lib, counter, key, expected):
    out = (ctypes.c_uint * 4)()
    lib.mc_philox(*counter, *key, out)
    assert tuple(out) == expected


def test_inverse_normal_cdf_inverts_the_cdf(lib):
    for p in [1e-15, 1e-9, 1e-4, 0.02, 0.02425, 0.3, 0.5, 0.9, 0.97575, 0.999, 1 - 1e-9]:
        x = lib.mc_norm_ppf(p)
        assert 0.5 * (1 + erf(x / sqrt(2))) == pytest.approx(p, rel=1e-12, abs=1e-16)
    assert lib.mc_norm_ppf(0.5) == pytest.approx(0.0, abs=1e-15)
    assert lib.mc_norm_ppf(0.975) == pytest.approx(1.959963984540054, rel=1e-13)


def _normals(lib, mode, n_paths, nd, seed=7, step=0):
    dirs = sobol_directions()
    out = np.empty((n_paths, nd))
    row = np.empty(nd)
    for p in range(n_paths):
        lib.mc_normals(p, step, nd, int(mode), seed, 0, dirs.ctypes.data, nd, row.ctypes.data)
        out[p] = row
    return out


def test_pseudo_random_normals_have_the_right_moments(lib):
    z = _normals(lib, Rng.PHILOX, 200_000, 4)
    assert abs(z.mean()) < 4 / sqrt(z.size)
    assert abs(z.var() - 1) < 4 * sqrt(2 / z.size)
    assert abs((z**4).mean() - 3) < 4 * sqrt(96 / z.size)
    correlation = np.corrcoef(z.T)
    assert np.abs(correlation - np.eye(4)).max() < 4 / sqrt(len(z))
    assert not np.allclose(z, _normals(lib, Rng.PHILOX, 200_000, 4, step=1))


def test_scrambled_sobol_points_are_stratified(lib):
    """A scrambled Sobol set of 2^k points puts one point in each of the 2^k equal slices, in every dimension."""
    n = 1 << 10
    z = _normals(lib, Rng.SOBOL, n, 6)
    u = 0.5 * (1 + np.vectorize(erf)(z / sqrt(2)))
    for dim in range(6):
        assert sorted(np.floor(u[:, dim] * n).astype(int)) == list(range(n))
    other = _normals(lib, Rng.SOBOL, n, 6, seed=8)
    assert not np.allclose(z, other)


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="no CUDA device")
@pytest.mark.parametrize("model_name", ["bs", "heston"])
def test_gpu_and_cpu_agree_stream_by_stream(model_name):
    """Same seed, same streams: the two builds of the core must produce the same sums, stream by stream.

    They are compiled by different compilers against different maths libraries, so agreement is to rounding,
    not bit for bit.
    """
    import cupy as cp

    correlation = [[1, 0.6, 0.5], [0.6, 1, 0.4], [0.5, 0.4, 1]]
    if model_name == "bs":
        model = BlackScholes([100, 80, 120], [0.25, 0.3, 0.2], rate=0.03, dividend=0.01, correlation=correlation)
    else:
        model = Heston([100, 80, 120], 0.05, 1.5, 0.06, 0.5, -0.6, rate=0.03, correlation=correlation)
    spec = Autocall(2.0, 8, coupon=0.03, first_call=2, ki_monitoring="continuous").spec()
    spec = ProductSpec(**{**spec.__dict__, "underlying": resolve_underlying(spec.underlying, model.spot)})
    plan = build(spec, [model, model.bumped(spot=1.01)], steps_per_year=50, antithetic=True, rng=Rng.PHILOX,
                 control="none")  # fmt: skip
    dirs = sobol_directions()[:1]
    threads, samples = 512, 40_000
    cpu = _Runner(plan, "cpu", "double", dirs, None)
    out_cpu = np.zeros((threads, plan.n_scen * layout.OUT_SIZE))
    aux_cpu = np.zeros((threads, plan.n_aux))
    cpu.lib.mc_run(*[a.ctypes.data for a in cpu.args], samples, threads, 0, 42, 0, out_cpu.ctypes.data,
                   aux_cpu.ctypes.data, 4)  # fmt: skip
    gpu = _Runner(plan, "gpu", "double", dirs, None)
    out_gpu = cp.zeros_like(cp.asarray(out_cpu))
    aux_gpu = cp.zeros_like(cp.asarray(aux_cpu))
    gpu.kernel((2,), (256,), (*gpu.args, np.int64(samples), np.int64(threads), np.int64(0), np.uint32(42),
                              np.uint32(0), out_gpu, aux_gpu))  # fmt: skip
    np.testing.assert_allclose(cp.asnumpy(out_gpu), out_cpu, rtol=1e-9, atol=1e-9)
    # A path sitting within rounding of a barrier may fall on either side: allow a handful of event flips.
    assert np.abs(cp.asnumpy(aux_gpu) - aux_cpu).sum() <= 4
