"""Synthetic booking data for a portfolio of hotels.

Each hotel has a capacity, a base price and its own demand level. Nightly
demand follows a Poisson distribution whose mean depends on season, day of the
week, local events and the price charged:

    lambda = base_demand * season * weekday * event * (price / ref_price) ** (-elasticity)

Rooms sold are min(demand, capacity), so observed sales are censored at
capacity, as in real hotel data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEKDAY_FACTOR = np.array([0.85, 0.85, 0.9, 0.95, 1.15, 1.25, 1.0])  # Mon..Sun


@dataclass(frozen=True)
class Hotel:
    hotel_id: str
    capacity: int
    ref_price: float
    base_demand: float
    elasticity: float

    def demand_mean(self, date: pd.Timestamp, price: float, event: float = 1.0) -> float:
        season = 1.0 + 0.3 * np.sin(2 * np.pi * (date.day_of_year - 100) / 365.25)
        weekday = WEEKDAY_FACTOR[date.day_of_week]
        return self.base_demand * season * weekday * event * (price / self.ref_price) ** (-self.elasticity)


def make_portfolio(n_hotels: int = 12, seed: int = 0) -> list[Hotel]:
    """Mix of small guesthouses and large hotels."""
    rng = np.random.default_rng(seed)
    hotels = []
    for i in range(n_hotels):
        cap = int(rng.choice([20, 45, 80, 150, 300]))
        hotels.append(Hotel(
            hotel_id=f"H{i:03d}",
            capacity=cap,
            ref_price=float(rng.uniform(70, 220)),
            base_demand=cap * float(rng.uniform(0.45, 0.8)),
            elasticity=float(rng.uniform(0.8, 2.0)),
        ))
    return hotels


def simulate_bookings(hotels: list[Hotel], start: str = "2024-01-01", days: int = 730,
                      price_noise: float = 0.15, seed: int = 1) -> pd.DataFrame:
    """Daily rooms sold under a historical pricing policy with random variation.

    Price variation in history is what makes price elasticity identifiable.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    events = pd.Series(1.0, index=dates)
    event_days = rng.choice(days, size=days // 30, replace=False)
    events.iloc[event_days] = rng.uniform(1.3, 1.8, size=event_days.size)

    rows = []
    for h in hotels:
        for d in dates:
            price = h.ref_price * float(np.exp(rng.normal(0, price_noise)))
            lam = h.demand_mean(d, price, events[d])
            demand = rng.poisson(lam)
            rows.append((h.hotel_id, d, h.capacity, price, events[d] > 1.0, demand, min(demand, h.capacity)))
    return pd.DataFrame(rows, columns=["hotel_id", "date", "capacity", "price", "event",
                                       "demand", "rooms_sold"])
