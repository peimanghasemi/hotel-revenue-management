"""Demand forecasting with a seasonal-naive baseline and gradient boosting.

The model predicts log demand from calendar features, price and lags, and is
evaluated with rolling-origin backtesting, so every forecast is made only with
data that would have been available at the time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["dow", "doy_sin", "doy_cos", "log_price", "event", "lag_7", "lag_14", "roll_28", "log_capacity"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["hotel_id", "date"]).copy()
    out["dow"] = out["date"].dt.day_of_week
    doy = out["date"].dt.day_of_year
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["log_price"] = np.log(out["price"])
    out["event"] = out["event"].astype(int)
    out["log_capacity"] = np.log(out["capacity"])
    g = out.groupby("hotel_id")["rooms_sold"]
    out["lag_7"] = g.shift(7)
    out["lag_14"] = g.shift(14)
    out["roll_28"] = g.transform(lambda s: s.shift(7).rolling(28, min_periods=7).mean())
    return out


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    """Weighted absolute percentage error, robust for small hotels with zero nights."""
    return float(np.abs(actual - pred).sum() / max(np.abs(actual).sum(), 1e-9))


class DemandModel:
    """Gradient boosting on log(1 + rooms sold)."""

    def __init__(self, **params):
        self.params = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "random_state": 0} | params
        self.model = HistGradientBoostingRegressor(**self.params)

    def fit(self, df: pd.DataFrame) -> DemandModel:
        d = df.dropna(subset=FEATURES)
        self.model.fit(d[FEATURES], np.log1p(d["rooms_sold"]))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.expm1(self.model.predict(df[FEATURES])).clip(min=0)


def seasonal_naive(df: pd.DataFrame) -> np.ndarray:
    """Same weekday last week."""
    return df["lag_7"].to_numpy()


def backtest(df: pd.DataFrame, n_folds: int = 4, horizon: int = 28) -> pd.DataFrame:
    """Rolling-origin backtest; returns WAPE of model and baseline per fold."""
    feats = add_features(df).dropna(subset=FEATURES)
    last = feats["date"].max()
    rows = []
    for k in range(n_folds, 0, -1):
        cutoff = last - pd.Timedelta(days=k * horizon)
        train = feats[feats["date"] <= cutoff]
        test = feats[(feats["date"] > cutoff) & (feats["date"] <= cutoff + pd.Timedelta(days=horizon))]
        model = DemandModel().fit(train)
        y = test["rooms_sold"].to_numpy()
        rows.append({"cutoff": cutoff.date(), "wape_model": wape(y, model.predict(test)),
                     "wape_seasonal_naive": wape(y, seasonal_naive(test))})
    return pd.DataFrame(rows)
