"""The HTTP service: pricing, risk grids, sample paths, calibration of the sample market, and the web interface.

    mcpricer serve            # http://127.0.0.1:8000

One simulation runs at a time (a lock guards the device). Requests are validated and their size is bounded
before anything is launched; a GPU that runs out of memory makes the request fall back to the CPU.
"""

import json
import logging
import math
import threading
import time
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..american import American, price_american
from ..calibration import SAMPLE_MARKET, _heston_vols, calibrate_heston, load_quotes
from ..curves import as_curve
from ..engine.build import time_grid
from ..engine.run import gpu_available, price, resolve_device
from ..models import Heston
from ..paths import sample_paths
from ..products import resolve_underlying
from ..reference import reference_price
from ..risk import risk_grid
from .schema import GridRequest, PathsRequest, PriceRequest, sample_surface

log = logging.getLogger("mcpricer.service")

WORK_LIMIT = {"gpu": 6e10, "cpu": 1e10}
"""Largest paths x steps x assets x scenarios a request may ask for: about a minute on each kind of device."""
CONVERGENCE_POINTS = 40

_PACKAGE = Path(__file__).resolve().parent.parent
_WEB = _PACKAGE / "webui"
_DATA = _PACKAGE / "data"
_device_lock = threading.Lock()


def _gpu_name() -> str | None:
    if not gpu_available():
        return None
    import cupy as cp

    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def _estimate(e) -> dict:
    return {"value": e.value, "std_error": e.std_error, "half_width": e.half_width}


def _clean(value):
    """JSON has no NaN or infinity: they become null."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _check_work(request, product, model, scenarios: int) -> str:
    """Refuses a request that is too large; returns the device it will run on."""
    device = resolve_device(request.settings.device)
    spec = product.spec()
    try:
        steps = len(time_grid(spec, model, request.settings.steps_per_year).times)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    draws = model.n_assets * (2 if isinstance(model, Heston) else 1)
    work = request.settings.paths * steps * draws * scenarios
    if work > WORK_LIMIT[device]:
        raise HTTPException(
            422,
            f"this run is {work:.1e} path-steps ({request.settings.paths:,} paths x {steps} steps x {draws} draws x "
            f"{scenarios} scenarios); the limit on the {device.upper()} is {WORK_LIMIT[device]:.0e}. "
            "Use fewer paths or fewer steps.",
        )
    return device


def _run(function, device: str, **kwargs):
    """Runs a pricing call under the device lock, falling back to the CPU if the GPU runs out of memory."""
    with _device_lock:
        try:
            return function(device=device, **kwargs)
        except Exception as error:  # noqa: BLE001 - only the out-of-memory case is handled, the rest is re-raised
            if device != "gpu" or "OutOfMemory" not in type(error).__name__:
                raise
            log.warning("GPU out of memory, retrying on the CPU: %s", error)
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
            return function(device="cpu", **kwargs)


def _build(request):
    try:
        model = request.model.build()
        product = request.product.build(model.n_assets)
        product.spec()
        resolve_underlying(product.spec().underlying, model.spot)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return product, model


def create_app() -> FastAPI:
    app = FastAPI(title="mcpricer", version=metadata.version("mcpricer"), docs_url="/api/docs", redoc_url=None)

    @app.exception_handler(ValueError)
    async def _value_error(_, error: ValueError):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": metadata.version("mcpricer"),
            "gpu": _gpu_name(),
            "default_device": resolve_device("auto"),
            "work_limit": WORK_LIMIT,
        }

    @app.post("/api/price")
    def price_endpoint(request: PriceRequest) -> dict:
        product, model = _build(request)
        s = request.settings
        reference = reference_price(product, model)
        started = time.perf_counter()
        if isinstance(product, American):
            if s.greeks or s.rng != "philox" or s.antithetic:
                raise HTTPException(422, "early exercise supports plain pseudo-random paths only, without Greeks")
            device = _check_work(request, product, model, 2)
            result = _run(price_american, device, product=product, model=model, paths=min(s.paths, 1 << 21),
                          seed=s.seed, steps_per_year=s.steps_per_year, precision=s.precision)  # fmt: skip
            convergence = []
        else:
            scenarios = 1 + (2 * model.n_assets + 4 if s.greeks else 0)
            device = _check_work(request, product, model, scenarios)
            running = []
            result = _run(
                price, device, product=product, model=model, paths=s.paths, seed=s.seed, antithetic=s.antithetic,
                rng=s.rng, precision=s.precision, greeks=s.greeks, steps_per_year=s.steps_per_year,
                batches=CONVERGENCE_POINTS, on_batch=running.append,
            )  # fmt: skip
            convergence = [{"paths": e.paths, "price": e.price, "half_width": e.half_width} for e in running]
        body = {
            "price": result.price,
            "std_error": result.std_error,
            "half_width": result.half_width,
            "paths": result.paths,
            "seconds": result.seconds,
            "wall_seconds": time.perf_counter() - started,
            "device": result.meta["device"],
            "gpu": _gpu_name() if result.meta["device"] == "gpu" else None,
            "reference": None,
            "greeks": None,
            "diagnostics": result.diagnostics,
            "meta": result.meta,
            "convergence": convergence,
        }
        if reference is not None:
            z = (result.price - reference.value) / result.std_error if result.std_error > 0 else 0.0
            body["reference"] = {
                "value": reference.value, "method": reference.method, "exact": reference.exact, "z": z,
                "inside": abs(z) <= analytic_z95(), "bound": result.meta.get("bound"),
            }  # fmt: skip
        if result.greeks is not None:
            g = result.greeks
            body["greeks"] = {
                "delta": [_estimate(e) for e in g.delta], "gamma": [_estimate(e) for e in g.gamma],
                "vega": _estimate(g.vega), "rho": _estimate(g.rho),
            }  # fmt: skip
        log.info("priced %s under %s: %d paths in %.3f s on %s", request.product.type, request.model.type,
                 result.paths, result.seconds, result.meta["device"])  # fmt: skip
        return _clean(body)

    @app.post("/api/risk-grid")
    def grid_endpoint(request: GridRequest) -> dict:
        product, model = _build(request)
        if isinstance(product, American):
            raise HTTPException(422, "the risk grid is not available for early exercise")
        s = request.settings
        device = _check_work(request, product, model, 1 + len(request.spot_moves) * len(request.vol_moves))
        grid = _run(
            risk_grid, device, product=product, model=model, spot_moves=request.spot_moves,
            vol_moves=request.vol_moves, paths=s.paths, seed=s.seed, antithetic=s.antithetic,
            precision=s.precision, steps_per_year=s.steps_per_year,
        )  # fmt: skip
        return _clean({
            "spot_moves": grid.spot_moves, "vol_moves": grid.vol_moves, "base": grid.base.price,
            "price": grid.price, "pnl": grid.pnl, "pnl_error": grid.pnl_error, "seconds": grid.seconds,
            "device": grid.meta["device"], "scenarios": grid.meta["scenarios"], "paths": grid.base.paths,
        })  # fmt: skip

    @app.post("/api/paths")
    def paths_endpoint(request: PathsRequest) -> dict:
        try:
            model = request.model.build()
            product = request.product.build(model.n_assets)
            sample = sample_paths(product, model, request.count, request.seed)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        return _clean({"times": sample.times, "levels": np.round(sample.levels, 5), "marks": sample.marks})

    @app.get("/api/calibration")
    def calibration_endpoint() -> dict:
        return _sample_calibration()

    for name in ("validation", "benchmarks"):

        def _report(name=name):
            path = _DATA / f"{name}.json"
            if not path.exists():
                raise HTTPException(404, f"no {name} report has been recorded")
            return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

        app.get(f"/api/{name}")(_report)

    if _WEB.exists():
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        # The page prices in the browser unless it is told that this service is behind it.
        served = page.replace('name="mcpricer-engine" content="browser"', 'name="mcpricer-engine" content="service"')

        @app.get("/")
        def index():
            return HTMLResponse(served)

        app.mount("/", StaticFiles(directory=_WEB), name="web")
    return app


def analytic_z95() -> float:
    from ..estimate import Z_95

    return Z_95


@lru_cache(maxsize=1)
def _sample_calibration() -> dict:
    """Heston and SVI fits of the synthetic sample market, with the curves the interface draws."""
    quotes = load_quotes()
    spot, rate, dividend = SAMPLE_MARKET["spot"], SAMPLE_MARKET["rate"], SAMPLE_MARKET["dividend"]
    started = time.perf_counter()
    fit = calibrate_heston(quotes, spot, rate, dividend)
    seconds = time.perf_counter() - started
    surface = sample_surface()
    model = fit.model
    fitted = (model.v0[0], model.kappa[0], model.theta[0], model.xi[0], model.rho[0])
    slices = []
    for t in surface.times:
        chosen = [q for q in quotes if q.maturity == t]
        forward = spot * math.exp((rate - dividend) * t)
        strikes = np.linspace(min(q.strike for q in chosen) * 0.97, max(q.strike for q in chosen) * 1.03, 41)
        curve = [type(chosen[0])(t, float(k), 0.2) for k in strikes]
        slices.append({
            "maturity": t, "forward": forward,
            "quotes": [{"strike": q.strike, "vol": q.vol, "half_spread": q.half_spread} for q in chosen],
            "strikes": strikes, "heston": _heston_vols(curve, spot, as_curve(rate), as_curve(dividend), fitted),
            "svi": surface.implied_vol(np.log(strikes / forward), t),
        })  # fmt: skip
    return _clean({
        "synthetic": True,
        "market": SAMPLE_MARKET,
        "truth": {"v0": 0.045, "kappa": 1.8, "theta": 0.06, "xi": 0.65, "rho": -0.72},
        "fitted": dict(zip(("v0", "kappa", "theta", "xi", "rho"), fitted, strict=True)),
        "rmse": fit.rmse, "max_error": fit.max_error, "inside_spread": fit.inside_spread, "feller": fit.feller,
        "seconds": seconds, "quotes": len(quotes), "slices": slices,
    })  # fmt: skip


__all__ = ["create_app"]
