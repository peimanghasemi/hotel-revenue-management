"""Data quality checks that run before training and before publishing prices."""

from __future__ import annotations

import pandas as pd

REQUIRED = {"hotel_id": "object", "date": "datetime64[ns]", "capacity": "int64", "price": "float64",
            "rooms_sold": "int64"}


class DataQualityError(ValueError):
    pass


def check_bookings(df: pd.DataFrame, max_missing_days: int = 3) -> list[str]:
    """Return a list of problems; raise if any is critical."""
    problems, critical = [], []
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise DataQualityError(f"missing columns {sorted(missing)}")
    if (df["price"] <= 0).any():
        critical.append("non-positive prices")
    if (df["rooms_sold"] < 0).any():
        critical.append("negative rooms sold")
    if (df["rooms_sold"] > df["capacity"]).any():
        critical.append("rooms sold above capacity")
    if df.duplicated(["hotel_id", "date"]).any():
        critical.append("duplicate hotel-date rows")
    for hid, g in df.groupby("hotel_id"):
        span = (g["date"].max() - g["date"].min()).days + 1
        if span - g["date"].nunique() > max_missing_days:
            problems.append(f"{hid}: {span - g['date'].nunique()} missing days")
    if critical:
        raise DataQualityError("; ".join(critical))
    return problems


def check_prices(prices: pd.DataFrame, ref: pd.Series, max_change: float = 0.5) -> None:
    """Guardrail before publishing: no price may move more than ``max_change`` from its reference."""
    rel = (prices.set_index("hotel_id")["price"] / ref).sub(1).abs()
    bad = rel[rel > max_change]
    if not bad.empty:
        raise DataQualityError(f"price change above {max_change:.0%} for {list(bad.index)}")
