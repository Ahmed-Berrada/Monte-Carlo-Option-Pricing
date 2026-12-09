"""The contracts the engine can price.

Every product pays on one "level": the price of a single asset, or the performance (price over its initial
fixing) of a basket, of the worst performer or of the best performer. A product describes itself to the engine
with `spec()`, which returns a `ProductSpec`: the payoff family, its parameters and the dates it needs on the
simulation grid.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from .engine.layout import MAX_ASSETS, Agg, Bar, Pay

Kind = Literal["call", "put"]


@dataclass(frozen=True)
class Underlying:
    """What the product's level is made of."""

    agg: Agg = Agg.SINGLE
    asset: int = 0
    weights: tuple[float, ...] | None = None
    fixing: tuple[float, ...] | None = None
    """Initial fixings the prices are divided by. None means "the spot when the product is priced"."""
    relative: bool = False
    """Whether the level is a performance (price / fixing) rather than a price."""


def Single(asset: int = 0, *, relative: bool = False, fixing: float | None = None) -> Underlying:
    """One asset: its price, or its performance when `relative` is set or a `fixing` is given."""
    return Underlying(
        Agg.SINGLE, asset, None, None if fixing is None else (float(fixing),), relative or fixing is not None
    )


def Basket(weights: Sequence[float], *, fixing: Sequence[float] | None = None) -> Underlying:
    """Weighted sum of performances."""
    return Underlying(Agg.BASKET, 0, tuple(map(float, weights)), _fix(fixing), True)


def WorstOf(*, fixing: Sequence[float] | None = None) -> Underlying:
    """The lowest performance among the model's assets."""
    return Underlying(Agg.WORST, 0, None, _fix(fixing), True)


def BestOf(*, fixing: Sequence[float] | None = None) -> Underlying:
    """The highest performance among the model's assets."""
    return Underlying(Agg.BEST, 0, None, _fix(fixing), True)


def _fix(fixing: Sequence[float] | None) -> tuple[float, ...] | None:
    return None if fixing is None else tuple(map(float, fixing))


@dataclass(frozen=True)
class ProductSpec:
    """A product as the engine sees it."""

    payoff: Pay
    maturity: float
    underlying: Underlying
    strike: float = 0.0
    cp: float = 1.0
    notional: float = 1.0
    cash: float = 1.0
    barrier_type: Bar = Bar.NONE
    barrier: float = 0.0
    rebate: float = 0.0
    continuous: bool = False
    """The barrier or the extremum is watched continuously (between the monitoring dates as well)."""
    monitor_times: tuple[float, ...] = ()
    average_times: tuple[float, ...] = ()
    include_start: bool = False
    asian_geometric: bool = False
    lookback_floating: bool = False
    obs_times: tuple[float, ...] = ()
    autocall_barrier: tuple[float, ...] = ()
    coupon_barrier: tuple[float, ...] = ()
    coupon: tuple[float, ...] = ()
    memory: bool = False
    ki_barrier: float = -1.0
    ki_monitored: bool = False
    path_dependent: bool = False


def _check(maturity: float, kind: str = "call") -> float:
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return 1.0 if kind == "call" else -1.0


def _schedule(spec: "int | Sequence[float]", maturity: float, what: str) -> tuple[float, ...]:
    """Dates from a count (equally spaced, ending at maturity) or from explicit times."""
    if isinstance(spec, int):
        if spec < 1:
            raise ValueError(f"{what}: at least one date is needed")
        return tuple(maturity * (k + 1) / spec for k in range(spec))
    times = tuple(float(t) for t in spec)
    if not times or any(t <= 0 or t > maturity + 1e-12 for t in times) or list(times) != sorted(set(times)):
        raise ValueError(f"{what}: dates must be increasing, positive and no later than maturity")
    return times


@dataclass(frozen=True)
class European:
    """Pays max(S - K, 0) for a call, max(K - S, 0) for a put, at maturity."""

    strike: float
    maturity: float
    kind: Kind = "call"
    underlying: Underlying = field(default_factory=Single)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        cp = _check(self.maturity, self.kind)
        return ProductSpec(Pay.VANILLA, self.maturity, self.underlying, self.strike, cp, self.notional)


@dataclass(frozen=True)
class Digital:
    """Pays `cash` at maturity if the option finishes in the money."""

    strike: float
    maturity: float
    kind: Kind = "call"
    cash: float = 1.0
    underlying: Underlying = field(default_factory=Single)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        cp = _check(self.maturity, self.kind)
        return ProductSpec(Pay.DIGITAL, self.maturity, self.underlying, self.strike, cp, self.notional, cash=self.cash)


@dataclass(frozen=True)
class Forward:
    """Pays S - K at maturity. Its price is known exactly, which makes it the engine's martingale test."""

    strike: float
    maturity: float
    underlying: Underlying = field(default_factory=Single)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        _check(self.maturity)
        return ProductSpec(Pay.FORWARD, self.maturity, self.underlying, self.strike, 1.0, self.notional)


_DIRECTIONS = {
    "up-and-out": Bar.UP_OUT,
    "down-and-out": Bar.DOWN_OUT,
    "up-and-in": Bar.UP_IN,
    "down-and-in": Bar.DOWN_IN,
}


@dataclass(frozen=True)
class Barrier:
    """A European option that is cancelled (out) or activated (in) when the level touches the barrier.

    `monitoring` is "continuous", a number of equally spaced dates, or explicit dates. The rebate is paid at
    maturity when an out option is knocked out or an in option is never activated.
    """

    strike: float
    maturity: float
    barrier: float
    direction: Literal["up-and-out", "down-and-out", "up-and-in", "down-and-in"]
    kind: Kind = "call"
    rebate: float = 0.0
    monitoring: "Literal['continuous'] | int | Sequence[float]" = "continuous"
    underlying: Underlying = field(default_factory=Single)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        cp = _check(self.maturity, self.kind)
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"direction must be one of {sorted(_DIRECTIONS)}")
        if self.barrier <= 0:
            raise ValueError("barrier must be positive")
        continuous = self.monitoring == "continuous"
        times = () if continuous else _schedule(self.monitoring, self.maturity, "monitoring")
        return ProductSpec(
            Pay.VANILLA, self.maturity, self.underlying, self.strike, cp, self.notional,
            barrier_type=_DIRECTIONS[self.direction], barrier=self.barrier, rebate=self.rebate,
            continuous=continuous, monitor_times=times, include_start=continuous, path_dependent=True,
        )  # fmt: skip


@dataclass(frozen=True)
class Asian:
    """An option on the average level over the observation dates (fixed strike)."""

    strike: float
    maturity: float
    observations: "int | Sequence[float]" = 12
    kind: Kind = "call"
    average: Literal["arithmetic", "geometric"] = "arithmetic"
    underlying: Underlying = field(default_factory=Single)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        cp = _check(self.maturity, self.kind)
        if self.average not in ("arithmetic", "geometric"):
            raise ValueError("average must be 'arithmetic' or 'geometric'")
        return ProductSpec(
            Pay.ASIAN, self.maturity, self.underlying, self.strike, cp, self.notional,
            average_times=_schedule(self.observations, self.maturity, "observations"),
            asian_geometric=self.average == "geometric", path_dependent=True,
        )  # fmt: skip


@dataclass(frozen=True)
class Lookback:
    """An option on the extremum of the level.

    With a `strike` (fixed strike): a call pays max(max S - K, 0), a put max(K - min S, 0).
    Without one (floating strike): a call pays S_T - min S, a put max S - S_T.
    `monitoring` is "continuous", a number of equally spaced dates, or explicit dates; the starting level counts.
    """

    maturity: float
    kind: Kind = "call"
    strike: float | None = None
    monitoring: "Literal['continuous'] | int | Sequence[float]" = "continuous"
    underlying: Underlying = field(default_factory=Single)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        cp = _check(self.maturity, self.kind)
        continuous = self.monitoring == "continuous"
        times = () if continuous else _schedule(self.monitoring, self.maturity, "monitoring")
        return ProductSpec(
            Pay.LOOKBACK, self.maturity, self.underlying, self.strike or 0.0, cp, self.notional,
            continuous=continuous, monitor_times=times, include_start=True,
            lookback_floating=self.strike is None, path_dependent=True,
        )  # fmt: skip


@dataclass(frozen=True)
class Autocall:
    """A Phoenix autocallable note, per unit of notional.

    On each observation date, in this order:

    - if the level is at or above the coupon barrier, the coupon is paid, together with every coupon missed so
      far when `memory` is set; otherwise the coupon is missed;
    - if the date is callable and the level is at or above the autocall barrier, the notional is repaid and the
      note ends.

    If the note reaches maturity, it repays the notional, unless the knock-in barrier was breached and the level
    ends below `strike`: it then repays level / strike. The breach is tested at maturity only
    (`ki_monitoring="maturity"`) or on every simulation step (`"continuous"`, in practice daily closes).

    Levels are performances: 1.0 is the initial fixing. `coupon` is per period, as a fraction of the notional.
    `first_call` is the index (from 1) of the first callable observation date; the last date is the maturity and
    is never an early redemption.
    """

    maturity: float
    observations: "int | Sequence[float]"
    autocall_barrier: "float | Sequence[float]" = 1.0
    coupon_barrier: "float | Sequence[float]" = 0.7
    coupon: "float | Sequence[float]" = 0.02
    ki_barrier: float = 0.6
    strike: float = 1.0
    memory: bool = True
    ki_monitoring: Literal["maturity", "continuous"] = "maturity"
    first_call: int = 1
    underlying: Underlying = field(default_factory=WorstOf)
    notional: float = 1.0

    def spec(self) -> ProductSpec:
        _check(self.maturity)
        times = _schedule(self.observations, self.maturity, "observations")
        if abs(times[-1] - self.maturity) > 1e-9:
            raise ValueError("the last observation date must be the maturity")
        if not self.underlying.relative:
            raise ValueError("an autocall needs a relative underlying, e.g. WorstOf() or Single(relative=True)")
        m = len(times)
        if not 1 <= self.first_call <= m:
            raise ValueError("first_call must be between 1 and the number of observation dates")

        def per_date(value, what: str) -> tuple[float, ...]:
            values = (float(value),) * m if isinstance(value, (int, float)) else tuple(map(float, value))
            if len(values) != m:
                raise ValueError(f"{what}: expected {m} entries, got {len(values)}")
            return values

        callable_levels = per_date(self.autocall_barrier, "autocall_barrier")
        never = float("inf")
        autocall = tuple(callable_levels[k] if self.first_call - 1 <= k < m - 1 else never for k in range(m))
        if self.ki_monitoring not in ("maturity", "continuous"):
            raise ValueError("ki_monitoring must be 'maturity' or 'continuous'")
        monitored = self.ki_monitoring == "continuous"
        return ProductSpec(
            Pay.AUTOCALL, self.maturity, self.underlying, self.strike, 1.0, self.notional,
            obs_times=times, autocall_barrier=autocall,
            coupon_barrier=per_date(self.coupon_barrier, "coupon_barrier"),
            coupon=per_date(self.coupon, "coupon"), memory=self.memory, ki_barrier=self.ki_barrier,
            ki_monitored=monitored, continuous=monitored, path_dependent=True,
        )  # fmt: skip


Product = European | Digital | Forward | Barrier | Asian | Lookback | Autocall


def resolve_underlying(underlying: Underlying, spots: Sequence[float]) -> Underlying:
    """Fills in the fixings and weights from the spots, so that later spot bumps do not move them."""
    n = len(spots)
    if n > MAX_ASSETS:
        raise ValueError(f"at most {MAX_ASSETS} assets")
    if underlying.agg == Agg.SINGLE:
        if not 0 <= underlying.asset < n:
            raise ValueError(f"asset {underlying.asset} is not in the model")
        if underlying.fixing is not None:
            fix = underlying.fixing[0]
        else:
            fix = spots[underlying.asset] if underlying.relative else 1.0
        fixing = tuple(fix if i == underlying.asset else 1.0 for i in range(n))
        return replace(underlying, fixing=fixing, weights=None)
    fixing = underlying.fixing if underlying.fixing is not None else tuple(spots)
    if len(fixing) != n:
        raise ValueError(f"fixing: expected {n} entries, got {len(fixing)}")
    weights = underlying.weights
    if underlying.agg == Agg.BASKET:
        if weights is None or len(weights) != n:
            raise ValueError(f"a basket needs {n} weights")
    else:
        weights = None
    return replace(underlying, fixing=tuple(fixing), weights=weights)
