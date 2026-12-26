# hotel-revenue-management

An end-to-end, production-style prototype of a hotel revenue management model:
demand forecasting, price elasticity, revenue-optimal nightly prices, and the
experiments that show whether a new pricing model actually earns hotels more.

It runs on simulated data for a portfolio of hotels, from 20-room guesthouses to
300-room hotels, so everything can be reproduced without private data.

| Part | Module | What it does |
|---|---|---|
| Data | `hrm.simulate` | nightly Poisson demand with seasonality, weekdays, events and price response; sales censored at capacity |
| Forecasting | `hrm.forecast` | gradient boosting on calendar, price and lag features, rolling-origin backtest against a seasonal-naive baseline (WAPE) |
| Pricing | `hrm.pricing` | per-hotel elasticity from uncensored nights, expected revenue `p · E[min(D(p), C)]`, optimal price within business guardrails |
| Experimentation | `hrm.experiments` | hotel-level A/B test with cluster bootstrap and CUPED variance reduction, difference-in-differences for non-random rollouts, power calculation |
| Data quality | `hrm.quality` | checks before training (capacity, duplicates, gaps) and guardrails before prices are published |
| MLOps | `hrm.pipeline`, `hrm.serve`, `dags/`, `Dockerfile` | train and recommend steps with MLflow tracking, SageMaker-style inference handler, daily Airflow DAG, container image, CI with GitHub Actions |

## Results on simulated data

```
python examples/run_demo.py
```

```
Backtest (WAPE, lower is better)
    cutoff  wape_model  wape_seasonal_naive
2025-05-30       0.076                0.152
2025-06-27       0.076                0.132
2025-07-25       0.086                0.151
```

The model roughly halves the error of the seasonal-naive baseline. Estimated
elasticities are close to the true ones; they are slightly too low for hotels
that often sell out, because censored nights are dropped and the remaining
nights over-represent low demand. Correcting this with a censored-demand
(Tobit or unconstraining) model is a natural next step.

## Why experiments matter

Hotels differ much more from each other than a pricing change moves their
revenue, so a naive A/B test on RevPAR needs many hotels. Using each hotel's
pre-period RevPAR as a covariate (CUPED) removes most of that variance:

```python
from hrm.experiments import ab_test, diff_in_diff, required_hotels

ab_test(df, metric="revpar")                          # wide CI
ab_test(df, metric="revpar", pre_metric="pre_revpar") # much narrower CI
required_hotels(sd_between=15, lift=4)                # hotels per arm for a plain test
```

When a model is rolled out to self-selected hotels instead of random ones,
`diff_in_diff` compares the change in treated hotels with the change in the
others, which removes level differences that a simple post-period comparison
would mistake for an effect.

## Production setup

* `hrm.pipeline.train` runs data checks, backtests, fits the model and logs
  parameters and metrics to MLflow when it is installed (`pip install .[mlops]`).
* `hrm.pipeline.recommend` produces one price per hotel and night and refuses to
  publish prices that move more than 50 % from the reference price.
* `hrm.serve` follows the `model_fn / input_fn / predict_fn / output_fn` layout
  of SageMaker inference containers.
* `dags/pricing_dag.py` checks data daily, retrains weekly and publishes prices
  (for example on Amazon MWAA).
* `Dockerfile` builds the image used by the DAG and the endpoint.

## Run

```bash
pip install -e ".[dev]"
pytest
python examples/run_demo.py
```

## Licence

MIT
