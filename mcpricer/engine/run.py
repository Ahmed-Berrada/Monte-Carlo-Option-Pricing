"""The pricing entry point: builds the plan, runs the core on the GPU or the CPU, reduces the sums."""

import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..estimate import Estimate
from ..models import Model
from ..products import Product, ProductSpec, resolve_underlying
from ..result import GreekEstimates, Result
from . import layout
from .build import Plan, build
from .layout import Ctrl, Pay, Rng
from .stats import RandomisedSums, Sums

SPOT_BUMP = 0.01
"""Relative spot move for delta and gamma."""
VOL_BUMP = 0.01
"""Absolute volatility move for vega."""
RATE_BUMP = 0.001
"""Absolute rate move for rho."""
_OUT_BUDGET = 256 << 20
"""Bytes of per-thread accumulators the engine allows itself."""


@dataclass(frozen=True)
class Bump:
    """A market move: spots multiplied by `spot`, volatilities shifted by `vol`, rates by `rate`."""

    spot: "float | tuple[float, ...]" = 1.0
    vol: float = 0.0
    rate: float = 0.0


@lru_cache(maxsize=1)
def sobol_directions() -> np.ndarray:
    path = Path(__file__).resolve().parent.parent / "data" / "sobol_directions.npz"
    return np.ascontiguousarray(np.load(path)["directions"], dtype=np.uint32)


def gpu_available() -> bool:
    try:
        from .compile import import_cupy

        return import_cupy().cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 - no CuPy, no driver, no device: all mean "no"
        return False


def resolve_device(device: str) -> str:
    if device == "auto":
        return "gpu" if gpu_available() else "cpu"
    if device not in ("gpu", "cpu"):
        raise ValueError("device must be 'auto', 'gpu' or 'cpu'")
    return device


class _Runner:
    """One device's view of a plan: holds the arrays where the core needs them and launches batches."""

    def __init__(self, plan: Plan, device: str, precision: str, dirs: np.ndarray, cpu_threads: int | None):
        self.plan, self.device = plan, device
        self.stride_out = plan.n_scen * layout.OUT_SIZE
        if device == "gpu":
            import cupy as cp

            from .compile import gpu_module

            self.cp = cp
            self.module = gpu_module(precision)
            self.kernel = self.module.get_function("mc_kernel")
            self.args = tuple(cp.asarray(a) for a in (plan.ip, plan.gp, plan.sflag, plan.sobs, plan.sp, dirs))
        else:
            from .compile import host_library

            self.lib = host_library(precision)
            self.args = (plan.ip, plan.gp, plan.sflag, plan.sobs, plan.sp, dirs)
            self.cpu_threads = cpu_threads or os.cpu_count() or 1

    def run(self, n_samples: int, threads: int, offset: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Sums over `n_samples` samples starting at sample index `offset`: (per scenario, diagnostics)."""
        lo, hi = seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
        plan = self.plan
        if self.device == "gpu":
            cp = self.cp
            out = cp.zeros((threads, self.stride_out))
            aux = cp.zeros((threads, plan.n_aux))
            block = 256
            self.kernel(
                ((threads + block - 1) // block,), (block,),
                (*self.args, np.int64(n_samples), np.int64(threads), np.int64(offset), np.uint32(lo),
                 np.uint32(hi), out, aux),
            )  # fmt: skip
            sums, diag = cp.asnumpy(out.sum(axis=0)), cp.asnumpy(aux.sum(axis=0))
        else:
            out = np.zeros((threads, self.stride_out))
            aux = np.zeros((threads, plan.n_aux))
            pointers = [a.ctypes.data for a in self.args]
            self.lib.mc_run(*pointers, n_samples, threads, offset, lo, hi, out.ctypes.data, aux.ctypes.data,
                            self.cpu_threads)  # fmt: skip
            sums, diag = out.sum(axis=0), aux.sum(axis=0)
        return sums.reshape(plan.n_scen, layout.OUT_SIZE), diag

    def store(self, n_samples: int, offset: int, seed: int):
        """Levels at every observation date for `n_samples` paths of the base scenario: (array, array module).

        The array has shape (n_samples, n_obs) and stays on the device that produced it.
        """
        lo, hi = seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
        n_obs = int(self.plan.ip[layout.IP.N_OBS])
        if self.device == "gpu":
            cp = self.cp
            levels, payoff = cp.empty((n_samples, n_obs)), cp.empty(n_samples)
            kernel = self.module.get_function("mc_store")
            block = 256
            kernel(
                ((n_samples + block - 1) // block,), (block,),
                (*self.args, np.int64(n_samples), np.int64(offset), np.uint32(lo), np.uint32(hi), levels, payoff),
            )  # fmt: skip
            return levels, cp
        levels, payoff = np.empty((n_samples, n_obs)), np.empty(n_samples)
        pointers = [a.ctypes.data for a in self.args]
        self.lib.mc_store(*pointers, n_samples, offset, lo, hi, levels.ctypes.data, payoff.ctypes.data,
                          self.cpu_threads)  # fmt: skip
        return levels, np


def _greek_models(model: Model) -> tuple[list[Model], dict]:
    """Bumped markets for the Greeks, ordered so that every up/down pair is adjacent."""
    models: list[Model] = []
    index: dict = {"spot": []}
    for i in range(model.n_assets):
        up = [1.0 + SPOT_BUMP if k == i else 1.0 for k in range(model.n_assets)]
        down = [1.0 - SPOT_BUMP if k == i else 1.0 for k in range(model.n_assets)]
        index["spot"].append((len(models) + 1, len(models) + 2))
        models += [model.bumped(spot=up), model.bumped(spot=down)]
    index["vol"] = (len(models) + 1, len(models) + 2)
    models += [model.bumped(vol=VOL_BUMP), model.bumped(vol=-VOL_BUMP)]
    index["rate"] = (len(models) + 1, len(models) + 2)
    models += [model.bumped(rate=RATE_BUMP), model.bumped(rate=-RATE_BUMP)]
    return models, index


def _diagnostics(spec: ProductSpec, plan: Plan, aux: np.ndarray, evaluations: int) -> dict:
    share = aux / evaluations
    if spec.payoff == Pay.AUTOCALL:
        called = share[:-1]
        times = np.array(spec.obs_times)
        return {
            "autocall_probability": [float(p) for p in called],
            "knock_in_loss_probability": float(share[-1]),
            "expected_life": float(called @ times + (1.0 - called.sum()) * spec.maturity),
        }
    out = {"in_the_money_probability": float(share[0])}
    if spec.barrier_type != layout.Bar.NONE:
        out["barrier_touch_probability"] = float(share[1])
    return out


def price(
    product: Product,
    model: Model,
    *,
    paths: int = 1 << 20,
    seed: int = 0,
    device: str = "auto",
    antithetic: bool = False,
    steps_per_year: int | None = None,
    precision: str = "double",
    rng: str = "philox",
    randomisations: int = 16,
    control: str = "auto",
    greeks: bool = False,
    scenarios: Mapping[str, Bump] | None = None,
    threads: int | None = None,
    batches: int = 1,
    on_batch: Callable[[Estimate], None] | None = None,
    cpu_threads: int | None = None,
) -> Result:
    """Price `product` under `model` by Monte Carlo.

    paths            simulated paths; an antithetic pair counts as two
    seed             same seed, same paths, on any device and with any batching
    device           "gpu", "cpu", or "auto" (the GPU when there is one)
    antithetic       pair every path with its mirror image
    steps_per_year   time steps when the model or the product needs a fine grid (default: 252, or 52 for Heston
                     without continuous monitoring); Black-Scholes is stepped exactly from date to date
    precision        "double", or "single" for float32 path arithmetic (sums stay in float64)
    rng              "philox" (pseudo-random) or "sobol" (scrambled Sobol points, `randomisations` independent
                     scramblings; the error is measured between them)
    control          control variate: "auto" (the geometric Asian when it applies), "none", "underlying",
                     "geometric"
    greeks           also return delta, gamma, vega and rho by finite differences with common random numbers
    scenarios        named market moves to reprice under, on the same paths
    threads          logical streams the samples are dealt to (does not change the result's distribution)
    batches          split the run into this many pieces; `on_batch` receives the running estimate after each
    """
    if precision not in ("double", "single"):
        raise ValueError("precision must be 'double' or 'single'")
    if rng not in ("philox", "sobol"):
        raise ValueError("rng must be 'philox' or 'sobol'")
    sobol = rng == "sobol"
    if sobol and antithetic:
        raise ValueError("antithetic sampling is for pseudo-random numbers; Sobol points are already balanced")
    if antithetic and paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    if paths < 2:
        raise ValueError("paths must be at least 2")

    if hasattr(product, "exercise"):
        raise ValueError("early exercise needs its own method: use price_american for this product")
    spec = product.spec()
    spec = ProductSpec(**{**spec.__dict__, "underlying": resolve_underlying(spec.underlying, model.spot)})
    models: list[Model] = [model]
    greek_index: dict = {}
    if greeks:
        bumped, greek_index = _greek_models(model)
        models += bumped
    names = list(scenarios or {})
    first_named = len(models)
    models += [model.bumped(spot=b.spot, vol=b.vol, rate=b.rate) for b in (scenarios or {}).values()]

    plan = build(
        spec, models, steps_per_year=steps_per_year, antithetic=antithetic,
        rng=Rng.SOBOL if sobol else Rng.PHILOX, control="none" if sobol else control,
    )  # fmt: skip
    device = resolve_device(device)
    dirs = sobol_directions()
    if sobol and len(plan.grid.times) * plan.draws_per_step > len(dirs):
        raise ValueError(
            f"this run needs {len(plan.grid.times) * plan.draws_per_step} Sobol dimensions; "
            f"{len(dirs)} are available. Use fewer steps or rng='philox'."
        )
    runner = _Runner(plan, device, precision, dirs if sobol else dirs[:1], cpu_threads)

    per_sample = 2 if antithetic else 1
    samples = paths // per_sample
    cap = max(256, _OUT_BUDGET // (plan.n_scen * layout.OUT_SIZE * 8))
    default_threads = 1 << 16 if device == "gpu" else 4096
    aux_total = np.zeros(plan.n_aux)
    started = time.perf_counter()

    if sobol:
        if randomisations < 2:
            raise ValueError("at least two randomisations are needed to measure the error")
        per_run = 1 << max((samples // randomisations).bit_length() - 1, 0)
        if per_run < 2:
            raise ValueError("too few paths for this many randomisations")
        totals: Sums | RandomisedSums = RandomisedSums(plan.n_scen)
        for r in range(randomisations):
            n_threads = min(threads or default_threads, per_run, cap)
            sums, aux = runner.run(per_run, n_threads, 0, seed + (r << 32) + r * 0x9E3779B1)
            totals.add(sums, per_run)
            aux_total += aux
            if on_batch:
                on_batch(totals.combination({0: 1.0}, totals.samples))
        samples = totals.samples
        paths = samples
    else:
        totals = Sums(plan.n_scen)
        batches = max(1, min(batches, samples // 2))
        edges = np.linspace(0, samples, batches + 1).astype(np.int64)
        for start, stop in zip(edges[:-1], edges[1:], strict=False):
            n = int(stop - start)
            n_threads = min(threads or default_threads, n, cap)
            sums, aux = runner.run(n, n_threads, int(start), seed)
            totals.add(sums, n)
            aux_total += aux
            if on_batch:
                on_batch(totals.combination({0: 1.0}, totals.samples * per_sample))
    seconds = time.perf_counter() - started

    meta = {
        "device": device, "precision": precision, "rng": rng, "antithetic": antithetic, "seed": seed,
        "steps": len(plan.grid.times), "scenarios": plan.n_scen, "samples": samples,
        "barrier_bridge": plan.grid.bridge, "monitoring_is_discretised": plan.grid.monitor_bias,
        "bumps": {"spot": SPOT_BUMP, "vol": VOL_BUMP, "rate": RATE_BUMP},
    }  # fmt: skip
    if sobol:
        meta["randomisations"] = randomisations

    estimate = totals.combination({0: 1.0}, paths)
    if plan.control != Ctrl.NONE and isinstance(totals, Sums):
        estimate, beta, kept = totals.with_control(0, plan.control_expectations[0], paths)
        meta["control"] = {"kind": plan.control.name.lower(), "beta": beta, "variance_kept": kept}

    greek_estimates = None
    if greeks:
        deltas, gammas = [], []
        for i, (up, down) in enumerate(greek_index["spot"]):
            h = SPOT_BUMP * model.spot[i]
            deltas.append(totals.combination({up: 0.5 / h, down: -0.5 / h}, paths))
            gammas.append(totals.combination({up: 1 / h**2, 0: -2 / h**2, down: 1 / h**2}, paths))
        up, down = greek_index["vol"]
        vega = totals.combination({up: 0.5 / VOL_BUMP, down: -0.5 / VOL_BUMP}, paths)
        up, down = greek_index["rate"]
        rho = totals.combination({up: 0.5 / RATE_BUMP, down: -0.5 / RATE_BUMP}, paths)
        greek_estimates = GreekEstimates(tuple(deltas), tuple(gammas), vega, rho)

    priced = {name: totals.combination({first_named + k: 1.0}, paths) for k, name in enumerate(names)}
    pnl = {name: totals.combination({first_named + k: 1.0, 0: -1.0}, paths) for k, name in enumerate(names)}
    evaluations = samples * per_sample
    return Result(
        estimate,
        greek_estimates,
        priced,
        pnl,
        _diagnostics(spec, plan, aux_total, evaluations),
        seconds,
        meta,
    )
