import json

import numpy as np
import pandas as pd
import pytest

from hrm import pipeline, serve
from hrm.experiments import ab_test, diff_in_diff, required_hotels
from hrm.forecast import backtest
from hrm.pricing import PriceOptimizer, estimate_elasticity, expected_sales
from hrm.quality import DataQualityError, check_bookings
from hrm.simulate import make_portfolio, simulate_bookings


@pytest.fixture(scope="module")
def data():
    hotels = make_portfolio(6, seed=3)
    return hotels, simulate_bookings(hotels, days=500, seed=4)


def test_simulated_sales_respect_capacity(data):
    _, df = data
    assert (df.rooms_sold <= df.capacity).all()
    assert (df.rooms_sold <= df.demand).all()


def test_model_beats_seasonal_naive(data):
    _, df = data
    bt = backtest(df, n_folds=2)
    assert (bt.wape_model < bt.wape_seasonal_naive).all()


def test_elasticity_is_recovered(data):
    hotels, df = data
    est = estimate_elasticity(df)
    true = pd.Series({h.hotel_id: h.elasticity for h in hotels})
    assert np.corrcoef(est, true[est.index])[0, 1] > 0.9
    assert (est - true[est.index]).abs().median() < 0.25


def test_expected_sales_limits():
    assert expected_sales(0.5, 100) == pytest.approx(0.5, rel=1e-6)
    assert expected_sales(1000, 20) == pytest.approx(20, rel=1e-6)


def test_price_bounds_follow_elasticity():
    # ample capacity: elastic demand -> lowest allowed price, inelastic -> highest
    el = PriceOptimizer(capacity=1000, ref_price=100, elasticity=2.0)
    inel = PriceOptimizer(capacity=1000, ref_price=100, elasticity=0.6)
    assert el.optimal_price(80)[0] == pytest.approx(70)
    assert inel.optimal_price(80)[0] == pytest.approx(150)


def test_capacity_constraint_gives_interior_price():
    opt = PriceOptimizer(capacity=40, ref_price=100, elasticity=2.0)
    price, _ = opt.optimal_price(lam_ref=60)
    assert 70 < price < 150


def test_scarce_capacity_raises_price():
    opt = PriceOptimizer(capacity=20, ref_price=100, elasticity=1.5)
    low, _ = opt.optimal_price(lam_ref=10)
    high, _ = opt.optimal_price(lam_ref=60)
    assert high > low


def _ab_data(n_hotels=120, lift=1.05, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for h in range(n_hotels):
        base = rng.normal(80, 15)
        treated = h % 2
        pre = base + rng.normal(0, 2)
        for _ in range(30):
            rows.append((h, treated, base * (lift if treated else 1.0) + rng.normal(0, 10), pre))
    return pd.DataFrame(rows, columns=["hotel_id", "treated", "revpar", "pre_revpar"])


def test_cuped_narrows_ci_and_detects_lift():
    df = _ab_data()
    plain = ab_test(df)
    cuped = ab_test(df, pre_metric="pre_revpar")
    assert (cuped["ci_high"] - cuped["ci_low"]) < 0.5 * (plain["ci_high"] - plain["ci_low"])
    assert cuped["ci_low"] > 0
    assert cuped["ci_low"] < 4.0 < cuped["ci_high"]


def test_diff_in_diff_removes_selection_bias():
    # treated hotels are bigger earners already (selection), true effect = +5
    rng = np.random.default_rng(1)
    rows = []
    for h in range(60):
        treated = int(h < 30)
        level = rng.normal(100 if treated else 70, 5)
        for post in (0, 1):
            for _ in range(20):
                y = level + 3 * post + 5 * treated * post + rng.normal(0, 4)
                rows.append((h, treated, post, y))
    res = diff_in_diff(pd.DataFrame(rows, columns=["hotel_id", "treated", "post", "revpar"]), n_boot=300)
    assert res["ci_low"] < 5 < res["ci_high"]
    assert res["naive_post_difference"] > 20  # naive comparison is badly biased


def test_power_calculation_monotone():
    assert required_hotels(20, 2) > required_hotels(20, 4) > 0


def test_quality_checks_catch_errors(data):
    _, df = data
    assert isinstance(check_bookings(df), list)
    bad = df.copy()
    bad.loc[bad.index[0], "rooms_sold"] = bad.loc[bad.index[0], "capacity"] + 5
    with pytest.raises(DataQualityError):
        check_bookings(bad)
    with pytest.raises(DataQualityError):
        check_bookings(pd.concat([df, df.head(1)]))


def test_pipeline_and_serving(tmp_path, data):
    _, df = data
    metrics = pipeline.train(df, tmp_path)
    assert metrics["wape_model"] < metrics["wape_seasonal_naive"]
    night = (df.date.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    recs = pipeline.recommend(df, tmp_path, night)
    assert len(recs) == df.hotel_id.nunique()
    assert (recs.price / recs.reference_price).between(0.69, 1.51).all()

    art = serve.model_fn(str(tmp_path))
    req = serve.input_fn(json.dumps({"hotel_id": "H000", "capacity": 45, "ref_price": 120, "expected_demand": 30}))
    out = json.loads(serve.output_fn(serve.predict_fn(req, art)))
    assert out["hotel_id"] == "H000" and out["price"] > 0
