"""Inference handler in the layout used by SageMaker endpoints.

SageMaker calls ``model_fn`` once when the container starts and ``predict_fn``
for every request. The same functions can be called locally for testing.
Request body: {"hotel_id": ..., "capacity": ..., "ref_price": ..., "expected_demand": ...}.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .pricing import PriceOptimizer


def model_fn(model_dir: str) -> dict:
    elasticity = pd.read_csv(Path(model_dir) / "elasticity.csv", index_col=0)["elasticity"]
    return {"elasticity": elasticity.to_dict()}


def input_fn(body: str, content_type: str = "application/json") -> dict:
    if content_type != "application/json":
        raise ValueError(f"unsupported content type {content_type}")
    return json.loads(body)


def predict_fn(request: dict, artefacts: dict) -> dict:
    e = float(artefacts["elasticity"].get(request["hotel_id"], 1.2))
    opt = PriceOptimizer(int(request["capacity"]), float(request["ref_price"]), max(e, 0.3))
    price, rev = opt.optimal_price(float(request["expected_demand"]))
    return {"hotel_id": request["hotel_id"], "price": round(price, 2), "expected_revenue": round(rev, 2)}


def output_fn(prediction: dict, accept: str = "application/json") -> str:
    return json.dumps(prediction)
