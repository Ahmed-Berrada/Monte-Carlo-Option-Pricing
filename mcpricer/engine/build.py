"""Turns a product and a model into the flat arrays the C++ core reads."""

from dataclasses import dataclass
from math import ceil, log, sqrt

import numpy as np

from ..models import BlackScholes, Heston, LocalVol, Model
from ..products import ProductSpec
from . import layout
from .layout import HS, IP, PP, Agg, Bar, Ctrl, Pay, Rng

LV_NX = 501
LV_X0 = -2.5
LV_DX = 0.01
"""The local-volatility table spans log-moneyness -2.5 to 2.5 (8 % to 1,218 % of the reference), flat outside."""

_TOL = 1e-10


@dataclass(frozen=True)
class Grid:
    times: tuple[float, ...]
    """End time of every step; the first step starts at 0."""
    bridge: bool
    """What happens between grid dates is accounted for exactly: barrier crossings by their probability, a
    lookback's extremum by sampling it (single asset, Black-Scholes)."""
    monitor_bias: bool
    """Continuous monitoring is approximated by monitoring at the grid dates."""


def default_steps_per_year(model: Model, spec: ProductSpec) -> int:
    if isinstance(model, Heston) and not spec.continuous:
        return 52
    return 252


def time_grid(spec: ProductSpec, model: Model, steps_per_year: int | None) -> Grid:
    exact = isinstance(model, BlackScholes)
    watched = spec.barrier_type != Bar.NONE or spec.payoff == Pay.LOOKBACK
    bridge = watched and spec.continuous and exact and model.n_assets == 1
    needs_fine = not exact or (spec.continuous and not bridge)
    points = {spec.maturity, *spec.monitor_times, *spec.average_times, *spec.obs_times}
    if needs_fine:
        per_year = steps_per_year or default_steps_per_year(model, spec)
        n = max(1, ceil(spec.maturity * per_year - 1e-9))
        points |= {spec.maturity * k / n for k in range(1, n + 1)}
    times: list[float] = []
    for t in sorted(points):
        if not times or t - times[-1] > _TOL:
            times.append(t)
    return Grid(tuple(times), bridge, spec.continuous and not bridge)


def _index(times: tuple[float, ...], t: float) -> int:
    j = int(np.argmin(np.abs(np.array(times) - t)))
    if abs(times[j] - t) > 1e-8:
        raise ValueError(f"date {t} is not on the simulation grid")
    return j


@dataclass(frozen=True)
class Offsets:
    spot: int
    ref: int
    weight: int
    chol: int
    mu: int
    sv: int
    heston: int
    pp: int
    obs_df: int
    ac_bar: int
    cpn_bar: int
    cpn: int
    stride: int

    @classmethod
    def of(cls, n: int, n_steps: int, n_obs: int) -> "Offsets":
        sizes = [n, n, n, n * n, n * n_steps, n * n_steps, n * layout.HS_SIZE, layout.PP_SIZE,
                 n_obs, n_obs, n_obs, n_obs]  # fmt: skip
        starts = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        return cls(*map(int, starts))


def scenario_block(model: Model, spec: ProductSpec, grid: Grid, off: Offsets) -> np.ndarray:
    """The per-scenario parameters: everything a bump of the market can change."""
    n, times = model.n_assets, grid.times
    n_steps = len(times)
    starts = (0.0, *times[:-1])
    block = np.zeros(off.stride)
    und = spec.underlying
    block[off.spot : off.spot + n] = model.spot
    block[off.ref : off.ref + n] = und.fixing
    if und.agg == Agg.BASKET:
        block[off.weight : off.weight + n] = und.weights
    elif und.agg == Agg.SINGLE:
        block[off.weight + und.asset] = 1.0
    block[off.chol : off.chol + n * n] = model.cholesky().ravel()

    for i in range(n):
        for j, (t0, t1) in enumerate(zip(starts, times, strict=False)):
            carry = model.rate.integral(t0, t1) - model.dividend[i].integral(t0, t1)
            if isinstance(model, BlackScholes):
                variance = model.vol[i].integral_sq(t0, t1)
                block[off.mu + i * n_steps + j] = carry - 0.5 * variance
                block[off.sv + i * n_steps + j] = sqrt(variance)
            else:
                block[off.mu + i * n_steps + j] = carry
        if isinstance(model, Heston):
            h = off.heston + i * layout.HS_SIZE
            block[h + HS.V0], block[h + HS.KAPPA], block[h + HS.THETA] = (
                model.v0[i],
                model.kappa[i],
                model.theta[i],
            )
            block[h + HS.XI], block[h + HS.RHO] = model.xi[i], model.rho[i]

    pp = off.pp
    block[pp + PP.STRIKE] = spec.strike
    block[pp + PP.CP] = spec.cp
    block[pp + PP.NOTIONAL] = spec.notional
    block[pp + PP.BARRIER] = spec.barrier
    block[pp + PP.REBATE] = spec.rebate
    block[pp + PP.KI_BARRIER] = spec.ki_barrier
    block[pp + PP.DF_FINAL] = model.rate.discount(spec.maturity)
    block[pp + PP.CASH] = spec.cash
    block[pp + PP.VOL_SHIFT] = model.vol_shift if isinstance(model, LocalVol) else 0.0
    m = len(spec.obs_times)
    block[off.obs_df : off.obs_df + m] = [model.rate.discount(t) for t in spec.obs_times]
    if spec.payoff == Pay.AUTOCALL:
        block[off.ac_bar : off.ac_bar + m] = np.minimum(spec.autocall_barrier, 1e30)
        block[off.cpn_bar : off.cpn_bar + m] = spec.coupon_barrier
        block[off.cpn : off.cpn + m] = spec.coupon
    return block


def control_kind(spec: ProductSpec, model: Model, control: str) -> Ctrl:
    und = spec.underlying
    geometric_ok = (
        spec.payoff == Pay.ASIAN and not spec.asian_geometric and isinstance(model, BlackScholes)
        and model.n_assets == 1
    )  # fmt: skip
    if control == "auto":
        return Ctrl.GEO_ASIAN if geometric_ok else Ctrl.NONE
    if control == "none":
        return Ctrl.NONE
    if control == "geometric":
        if not geometric_ok:
            raise ValueError("the geometric control needs an arithmetic Asian on one Black-Scholes asset")
        return Ctrl.GEO_ASIAN
    if control == "underlying":
        if und.agg not in (Agg.SINGLE, Agg.BASKET):
            raise ValueError("the underlying control needs a single asset or a basket")
        return Ctrl.UNDERLYING
    raise ValueError("control must be 'auto', 'none', 'underlying' or 'geometric'")


def control_expectation(kind: Ctrl, spec: ProductSpec, model: Model) -> float:
    """Exact expectation of the control variate under `model`."""
    if kind == Ctrl.NONE:
        return 0.0
    und, t = spec.underlying, spec.maturity
    df = model.rate.discount(t)
    if kind == Ctrl.UNDERLYING:
        weights = und.weights if und.agg == Agg.BASKET else [float(i == und.asset) for i in range(model.n_assets)]
        level = sum(w * model.forward(i, t) / und.fixing[i] for i, w in enumerate(weights) if w)
        return spec.notional * df * level
    from ..analytic import geometric_asian_price

    return spec.notional * geometric_asian_price(
        model.spot[0] / und.fixing[0], spec.strike, spec.average_times, model.rate, model.dividend[0],
        model.vol[0], t, "call" if spec.cp > 0 else "put",
    )  # fmt: skip


@dataclass(frozen=True)
class Plan:
    """Everything one run needs, ready to hand to either build of the core."""

    ip: np.ndarray
    gp: np.ndarray
    sflag: np.ndarray
    sobs: np.ndarray
    sp: np.ndarray
    grid: Grid
    n_scen: int
    n_aux: int
    control: Ctrl
    control_expectations: tuple[float, ...]
    draws_per_step: int


def build(
    spec: ProductSpec, models: list[Model], *, steps_per_year: int | None, antithetic: bool, rng: Rng,
    control: str,
) -> Plan:  # fmt: skip
    """`models[0]` is the base market; the others are its bumped copies, in the order the core will run them."""
    base = models[0]
    n = base.n_assets
    grid = time_grid(spec, base, steps_per_year)
    times = grid.times
    n_steps, n_obs = len(times), len(spec.obs_times)
    off = Offsets.of(n, n_steps, n_obs)
    ctrl = control_kind(spec, base, control)

    model_id = {BlackScholes: layout.Model.BS, LocalVol: layout.Model.LV, Heston: layout.Model.HESTON}[type(base)]
    und = spec.underlying
    agg = und.agg
    if agg == Agg.SINGLE and n > 1:
        agg = Agg.BASKET  # one asset among several: a basket with a single unit weight

    gp = np.zeros(layout.GP_HEADER + n_steps + (n * n_steps * LV_NX if model_id == layout.Model.LV else 0))
    gp[layout.GP_LV_X0], gp[layout.GP_LV_DX] = LV_X0, LV_DX
    off_dt = layout.GP_HEADER
    starts = (0.0, *times[:-1])
    gp[off_dt : off_dt + n_steps] = np.diff((0.0, *times))
    off_lv = off_dt + n_steps
    if isinstance(base, LocalVol):
        x = LV_X0 + LV_DX * np.arange(LV_NX)
        table = gp[off_lv:].reshape(n, n_steps, LV_NX)
        for i, surface in enumerate(base.surface):
            gp[layout.GP_LV_LOGREF + i] = log(surface.ref)
            for j, t0 in enumerate(starts):
                table[i, j] = surface.sigma(t0, x)

    sflag = np.zeros(n_steps, dtype=np.int32)
    sobs = np.full(n_steps, -1, dtype=np.int32)
    if spec.continuous:
        sflag |= layout.SF_MONITOR
    for t in spec.monitor_times:
        sflag[_index(times, t)] |= layout.SF_MONITOR
    for t in spec.average_times:
        sflag[_index(times, t)] |= layout.SF_AVERAGE
    for k, t in enumerate(spec.obs_times):
        sobs[_index(times, t)] = k

    n_aux = n_obs + 1 if spec.payoff == Pay.AUTOCALL else 2
    ip = np.zeros(layout.IP_SIZE, dtype=np.int32)
    ip[IP.N_ASSETS], ip[IP.N_STEPS], ip[IP.MODEL], ip[IP.AGG] = n, n_steps, model_id, agg
    ip[IP.PAYOFF], ip[IP.BAR_TYPE], ip[IP.BAR_BRIDGE] = spec.payoff, spec.barrier_type, grid.bridge
    ip[IP.INCLUDE_START], ip[IP.ASIAN_GEO] = spec.include_start, spec.asian_geometric
    ip[IP.LOOKBACK_FLOATING], ip[IP.AC_MEMORY] = spec.lookback_floating, spec.memory
    ip[IP.AC_KI_MONITORED], ip[IP.CONTROL], ip[IP.ANTITHETIC] = spec.ki_monitored, ctrl, antithetic
    ip[IP.RNG], ip[IP.N_OBS], ip[IP.N_SCEN], ip[IP.SP_STRIDE] = rng, n_obs, len(models), off.stride
    ip[IP.N_AUX], ip[IP.LV_NX], ip[IP.OFF_DT], ip[IP.OFF_LV] = n_aux, LV_NX, off_dt, off_lv
    for name in (
        "spot",
        "ref",
        "weight",
        "chol",
        "mu",
        "sv",
        "heston",
        "pp",
        "obs_df",
        "ac_bar",
        "cpn_bar",
        "cpn",
    ):
        ip[IP[f"OFF_{name.upper()}"]] = getattr(off, name)

    sp = np.concatenate([scenario_block(m, spec, grid, off) for m in models])
    expectations = tuple(control_expectation(ctrl, spec, m) for m in models)
    draws = 2 * n if model_id == layout.Model.HESTON else n + int(spec.payoff == Pay.LOOKBACK and grid.bridge)
    return Plan(ip, gp, sflag, sobs, sp, grid, len(models), n_aux, ctrl, expectations, draws)


__all__ = ["Grid", "Plan", "build", "time_grid"]
