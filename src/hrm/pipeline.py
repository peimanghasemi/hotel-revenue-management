"""Training and price recommendation pipeline.

Each step is a plain function so it can run locally, in tests, or as a task in
the Airflow DAG in ``dags/``. Metrics and parameters are logged to MLflow when it
is installed (``pip install mlflow``) and silently skipped otherwise.
"""

from __future__ import annotations

import contextlib
import json
import pickle
from pathlib import Path

import pandas as pd

from .forecast import FEATURES, DemandModel, add_features, backtest
from .pricing import PriceOptimizer, estimate_elasticity
from .quality import check_bookings, check_prices

try:
    import mlflow
except ImportError:  # optional dependency
    mlflow = None


@contextlib.contextmanager
def _run(name: str):
    if mlflow is None:
        yield None
    else:
        with mlflow.start_run(run_name=name) as run:
            yield run


def _log(params: dict | None = None, metrics: dict | None = None) -> None:
    if mlflow is not None:
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)


def train(bookings: pd.DataFrame, out_dir: Path) -> dict:
    check_bookings(bookings)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with _run("train"):
        bt = backtest(bookings, n_folds=3)
        metrics = {"wape_model": float(bt.wape_model.mean()),
                   "wape_seasonal_naive": float(bt.wape_seasonal_naive.mean())}
        model = DemandModel().fit(add_features(bookings))
        elasticity = estimate_elasticity(bookings)
        _log(model.params, metrics)
    (out_dir / "model.pkl").write_bytes(pickle.dumps(model))
    elasticity.to_csv(out_dir / "elasticity.csv")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def recommend(bookings: pd.DataFrame, model_dir: Path, night: str) -> pd.DataFrame:
    """Recommended price per hotel for one future night."""
    model: DemandModel = pickle.loads((Path(model_dir) / "model.pkl").read_bytes())
    elasticity = pd.read_csv(Path(model_dir) / "elasticity.csv", index_col=0)["elasticity"]
    night = pd.Timestamp(night)
    hist = bookings[bookings["date"] < night]
    ref_price = hist.groupby("hotel_id")["price"].median()
    capacity = hist.groupby("hotel_id")["capacity"].first()

    future = pd.DataFrame({"hotel_id": ref_price.index, "date": night, "capacity": capacity.values,
                           "price": ref_price.values, "event": False, "rooms_sold": 0})
    frame = add_features(pd.concat([hist, future], ignore_index=True))
    rows = frame[frame["date"] == night].dropna(subset=FEATURES)
    lam_ref = pd.Series(model.predict(rows), index=rows["hotel_id"])

    recs = []
    for hid, lam in lam_ref.items():
        opt = PriceOptimizer(int(capacity[hid]), float(ref_price[hid]), float(max(elasticity[hid], 0.3)))
        price, rev = opt.optimal_price(float(lam))
        recs.append({"hotel_id": hid, "night": night.date(), "price": round(price, 2),
                     "expected_revenue": round(rev, 2), "reference_price": round(float(ref_price[hid]), 2)})
    out = pd.DataFrame(recs)
    check_prices(out, ref_price, max_change=0.51)
    return out
