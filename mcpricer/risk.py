"""Risk views built on `price`: every scenario is repriced on the same paths, in one launch."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .engine.run import Bump, price
from .estimate import Estimate
from .models import Model
from .products import Product


@dataclass(frozen=True)
class RiskGrid:
    """Prices and profit-and-loss of a product over a grid of spot and volatility moves."""

    spot_moves: tuple[float, ...]
    """Relative spot moves: -0.1 is spots down 10 %."""
    vol_moves: tuple[float, ...]
    """Absolute volatility moves: 0.05 is volatilities up 5 points."""
    base: Estimate
    price: np.ndarray
    """price[i, j] under spot_moves[i] and vol_moves[j]."""
    pnl: np.ndarray
    """price[i, j] minus the base price."""
    pnl_error: np.ndarray
    """Standard error of each P&L. Far smaller than the error of a price, thanks to common random numbers."""
    seconds: float
    meta: dict


def risk_grid(product: Product, model: Model, spot_moves: Sequence[float], vol_moves: Sequence[float],
              **kwargs) -> RiskGrid:  # fmt: skip
    """Reprice `product` under every combination of the moves. Other arguments go to `price`."""
    spot_moves, vol_moves = tuple(map(float, spot_moves)), tuple(map(float, vol_moves))
    scenarios = {(i, j): Bump(spot=1.0 + s, vol=v) for i, s in enumerate(spot_moves) for j, v in enumerate(vol_moves)}
    result = price(product, model, scenarios=scenarios, **kwargs)
    shape = (len(spot_moves), len(vol_moves))
    prices, pnl, errors = np.empty(shape), np.empty(shape), np.empty(shape)
    for key in scenarios:
        prices[key] = result.scenarios[key].price
        pnl[key] = result.pnl[key].value
        errors[key] = result.pnl[key].std_error
    return RiskGrid(spot_moves, vol_moves, result.estimate, prices, pnl, errors, result.seconds, result.meta)
