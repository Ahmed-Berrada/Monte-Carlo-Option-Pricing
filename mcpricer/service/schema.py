"""The JSON the service accepts, and its translation into products and models.

Every numeric field is bounded: a request can ask for a large simulation, not for an unbounded one.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from .. import products as P
from ..american import American
from ..calibration import SAMPLE_MARKET, fit_surface, load_quotes
from ..models import BlackScholes, Heston, LocalVol
from ..surface import dupire_surface

Positive = Annotated[float, Field(gt=0, le=1e7)]
Level = Annotated[float, Field(gt=0, le=100)]
Rate = Annotated[float, Field(ge=-0.2, le=0.5)]
Vol = Annotated[float, Field(gt=0.001, le=3.0)]
Years = Annotated[float, Field(gt=0, le=30)]
Dates = Annotated[int, Field(ge=1, le=400)]


class _Strict(BaseModel):
    model_config = {"extra": "forbid"}


class ModelIn(_Strict):
    type: Literal["black_scholes", "heston", "local_vol"] = "black_scholes"
    spot: Annotated[list[Positive], Field(min_length=1, max_length=8)] = [100.0]
    rate: Rate = 0.03
    dividend: Rate = 0.0
    correlation: Annotated[float, Field(gt=-0.99, lt=0.99)] = 0.5
    """One number for every pair of assets."""
    vol: Annotated[list[Vol], Field(min_length=1, max_length=8)] = [0.2]
    v0: Annotated[float, Field(ge=0, le=4)] = 0.04
    kappa: Annotated[float, Field(gt=0, le=50)] = 1.5
    theta: Annotated[float, Field(gt=0, le=4)] = 0.06
    xi: Annotated[float, Field(gt=0, le=5)] = 0.5
    rho: Annotated[float, Field(gt=-1, lt=1)] = -0.7

    def build(self):
        n = len(self.spot)
        correlation = self.correlation if n > 1 else None
        if n > 1 and self.correlation <= -1 / (n - 1):
            raise ValueError(f"a common correlation of {self.correlation} is not possible between {n} assets")
        if self.type == "heston":
            return Heston(self.spot, self.v0, self.kappa, self.theta, self.xi, self.rho, rate=self.rate,
                          dividend=self.dividend, correlation=correlation)  # fmt: skip
        if self.type == "local_vol":
            if n != 1:
                raise ValueError("the sample local-volatility surface is for one asset")
            return sample_local_vol(self.spot[0])
        vols = self.vol if len(self.vol) == n else [self.vol[0]] * n
        return BlackScholes(self.spot, vols, rate=self.rate, dividend=self.dividend, correlation=correlation)


_sample_surface = None


def sample_surface():
    """The SVI surface fitted to the synthetic sample quotes (fitted once)."""
    global _sample_surface
    if _sample_surface is None:
        _sample_surface = fit_surface(load_quotes(), **SAMPLE_MARKET)
    return _sample_surface


def sample_local_vol(spot: float) -> LocalVol:
    """Local volatility of the sample market, with the surface scaled to `spot`."""
    market = SAMPLE_MARKET
    surface = dupire_surface(sample_surface(), spot, market["rate"], market["dividend"])
    return LocalVol(spot, surface, rate=market["rate"], dividend=market["dividend"])


class ProductIn(_Strict):
    type: Literal["european", "digital", "barrier", "asian", "lookback", "autocall", "american"] = "european"
    underlying: Literal["single", "basket", "worst", "best"] = "single"
    kind: Literal["call", "put"] = "call"
    strike: Positive = 100.0
    maturity: Years = 1.0
    cash: Positive = 1.0
    barrier: Positive = 120.0
    direction: Literal["up-and-out", "down-and-out", "up-and-in", "down-and-in"] = "up-and-out"
    rebate: Annotated[float, Field(ge=0, le=1e7)] = 0.0
    monitoring: Literal["continuous"] | Dates = "continuous"
    observations: Dates = 12
    average: Literal["arithmetic", "geometric"] = "arithmetic"
    floating: bool = True
    autocall_barrier: Level = 1.0
    coupon_barrier: Level = 0.7
    coupon: Annotated[float, Field(ge=0, le=1)] = 0.02
    ki_barrier: Annotated[float, Field(ge=0, le=100)] = 0.6
    memory: bool = True
    ki_monitoring: Literal["maturity", "continuous"] = "maturity"
    first_call: Dates = 1
    exercise: Dates = 50

    @model_validator(mode="after")
    def _coherent(self):
        if self.type == "autocall" and self.first_call > self.observations:
            raise ValueError("first_call cannot be after the last observation date")
        return self

    def build(self, n_assets: int):
        relative = self.type == "autocall" or self.underlying != "single"
        if self.underlying == "single":
            underlying = P.Single(relative=self.type == "autocall")
        elif self.underlying == "basket":
            underlying = P.Basket([1.0 / n_assets] * n_assets)
        else:
            underlying = P.WorstOf() if self.underlying == "worst" else P.BestOf()
        strike = self.strike
        if relative and self.type != "autocall" and strike > 10:
            raise ValueError(
                "on a basket, a worst-of or a best-of, levels are performances: a strike of 1 is at the money"
            )
        common = {"underlying": underlying}
        if self.type == "european":
            return P.European(strike, self.maturity, self.kind, **common)
        if self.type == "digital":
            return P.Digital(strike, self.maturity, self.kind, self.cash, **common)
        if self.type == "barrier":
            return P.Barrier(strike, self.maturity, self.barrier, self.direction, self.kind, self.rebate,
                             self.monitoring, **common)  # fmt: skip
        if self.type == "asian":
            return P.Asian(strike, self.maturity, self.observations, self.kind, self.average, **common)
        if self.type == "lookback":
            return P.Lookback(self.maturity, self.kind, None if self.floating else strike, self.monitoring, **common)
        if self.type == "american":
            return American(strike, self.maturity, self.kind, self.exercise, **common)
        return P.Autocall(self.maturity, self.observations, self.autocall_barrier, self.coupon_barrier, self.coupon,
                          self.ki_barrier, 1.0, self.memory, self.ki_monitoring, self.first_call, **common)  # fmt: skip


class SettingsIn(_Strict):
    paths: Annotated[int, Field(ge=1_000, le=1 << 28)] = 1 << 20
    seed: Annotated[int, Field(ge=0, lt=1 << 63)] = 42
    device: Literal["auto", "gpu", "cpu"] = "auto"
    antithetic: bool = False
    rng: Literal["philox", "sobol"] = "philox"
    precision: Literal["double", "single"] = "double"
    greeks: bool = False
    steps_per_year: Annotated[int, Field(ge=1, le=2000)] | None = None


class PriceRequest(_Strict):
    product: ProductIn = ProductIn()
    model: ModelIn = ModelIn()
    settings: SettingsIn = SettingsIn()


class GridRequest(PriceRequest):
    spot_moves: Annotated[list[Annotated[float, Field(gt=-0.95, le=2)]], Field(min_length=1, max_length=25)]
    vol_moves: Annotated[list[Annotated[float, Field(ge=-0.5, le=1)]], Field(min_length=1, max_length=25)]


class PathsRequest(_Strict):
    product: ProductIn = ProductIn()
    model: ModelIn = ModelIn()
    count: Annotated[int, Field(ge=1, le=400)] = 120
    seed: Annotated[int, Field(ge=0, lt=1 << 63)] = 42
