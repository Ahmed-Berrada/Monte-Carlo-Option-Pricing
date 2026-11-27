"""The contract being priced."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Option:
    """A European option on a non-dividend-paying asset that follows geometric Brownian motion."""

    spot: float
    strike: float
    rate: float
    """Risk-free rate, continuously compounded, per year."""
    volatility: float
    """Annualised volatility."""
    maturity: float
    """Time to expiry in years."""
    kind: Literal["call", "put"] = "call"

    def __post_init__(self) -> None:
        if self.spot <= 0 or self.strike <= 0:
            raise ValueError("spot and strike must be positive")
        if self.volatility <= 0 or self.maturity <= 0:
            raise ValueError("volatility and maturity must be positive")
        if self.kind not in ("call", "put"):
            raise ValueError("kind must be 'call' or 'put'")
