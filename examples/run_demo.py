"""End-to-end demo on simulated data.

    python examples/run_demo.py
"""

import tempfile

import pandas as pd

from hrm import pipeline
from hrm.forecast import backtest
from hrm.pricing import estimate_elasticity
from hrm.simulate import make_portfolio, simulate_bookings

hotels = make_portfolio(8)
bookings = simulate_bookings(hotels, days=600)

print("Backtest (WAPE, lower is better)")
print(backtest(bookings, n_folds=3).round(3).to_string(index=False))

est = estimate_elasticity(bookings)
print("\nPrice elasticity, estimated vs true")
print(pd.DataFrame({"estimated": est, "true": [h.elasticity for h in hotels]}).round(2).T.to_string())

model_dir = tempfile.mkdtemp()
pipeline.train(bookings, model_dir)
night = (bookings.date.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
print(f"\nRecommended prices for {night}")
print(pipeline.recommend(bookings, model_dir, night).to_string(index=False))
