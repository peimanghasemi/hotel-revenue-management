"""Price elasticity estimation and revenue-optimal nightly prices.

Elasticity is estimated per hotel with a log-log regression that controls for
weekday, season and events. Only nights that did not sell out are used,
because sold-out nights hide the true demand (censoring).

Given an expected demand curve lambda(p) = lambda_ref * (p / p_ref) ** (-e) and
Poisson demand, expected revenue with capacity C is

    R(p) = p * E[min(D(p), C)],  D(p) ~ Poisson(lambda(p)),

which is maximised over a price grid within business bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson


def estimate_elasticity(df: pd.DataFrame) -> pd.Series:
    """Own-price elasticity per hotel from uncensored nights (OLS on log demand)."""
    out = {}
    for hid, g in df.groupby("hotel_id"):
        g = g[(g["rooms_sold"] < g["capacity"]) & (g["rooms_sold"] > 0)]
        doy = g["date"].dt.day_of_year.to_numpy()
        x = np.column_stack([
            np.ones(len(g)), np.log(g["price"]),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            g["event"].astype(float),
            pd.get_dummies(g["date"].dt.day_of_week, drop_first=True).to_numpy(float),
        ])
        beta, *_ = np.linalg.lstsq(x, np.log(g["rooms_sold"].to_numpy()), rcond=None)
        out[hid] = -beta[1]
    return pd.Series(out, name="elasticity")


def expected_sales(lam: float, capacity: int) -> float:
    """E[min(D, C)] for Poisson demand."""
    k = np.arange(capacity)
    return float(capacity - np.sum((capacity - k) * poisson.pmf(k, lam)))


@dataclass(frozen=True)
class PriceOptimizer:
    capacity: int
    ref_price: float
    elasticity: float
    min_factor: float = 0.7   # business guardrails relative to the reference price
    max_factor: float = 1.5
    grid_size: int = 81

    def revenue(self, price: float, lam_ref: float) -> float:
        lam = lam_ref * (price / self.ref_price) ** (-self.elasticity)
        return price * expected_sales(lam, self.capacity)

    def optimal_price(self, lam_ref: float) -> tuple[float, float]:
        grid = np.linspace(self.min_factor, self.max_factor, self.grid_size) * self.ref_price
        rev = np.array([self.revenue(p, lam_ref) for p in grid])
        i = int(rev.argmax())
        return float(grid[i]), float(rev[i])
