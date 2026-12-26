"""Measuring the impact of a new pricing model.

Hotels differ a lot in size and demand, so a new pricing model is evaluated by
randomising at hotel level and comparing revenue per available room (RevPAR).

* ``ab_test``           difference in means with a cluster (hotel-level) bootstrap CI,
                        optionally with CUPED variance reduction
* ``diff_in_diff``      treatment effect when the rollout was not randomised,
                        using the pre-period to remove level differences
* ``required_hotels``   rough power calculation for planning a test
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def ab_test(df: pd.DataFrame, metric: str = "revpar", pre_metric: str | None = None,
            n_boot: int = 2000, seed: int = 0) -> dict:
    """Hotel-level A/B test with a cluster bootstrap CI.

    ``df`` has one row per hotel-night with columns hotel_id, treated, metric and
    optionally ``pre_metric`` (the hotel's RevPAR before the test). With a
    pre-period metric the estimate uses CUPED, which removes the part of the
    variance explained by how strong each hotel already was and narrows the CI.
    """
    cols = [metric] + ([pre_metric] if pre_metric else [])
    h = df.groupby(["hotel_id", "treated"])[cols].mean().reset_index()
    y = h[metric].to_numpy()
    if pre_metric:
        x = h[pre_metric].to_numpy()
        theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
        y = y - theta * (x - x.mean())
    t, c = y[h.treated.to_numpy() == 1], y[h.treated.to_numpy() == 0]
    effect = t.mean() - c.mean()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(t, t.size).mean() - rng.choice(c, c.size).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"effect": float(effect), "ci_low": float(lo), "ci_high": float(hi),
            "relative_lift": float(effect / h.loc[h.treated == 0, metric].mean())}


def diff_in_diff(df: pd.DataFrame, metric: str = "revpar", n_boot: int = 1000, seed: int = 0) -> dict:
    """Two-period DiD on hotel-level means with a hotel-cluster bootstrap.

    ``df`` columns: hotel_id, treated (0/1), post (0/1), metric.
    """
    m = df.groupby(["hotel_id", "treated", "post"])[metric].mean().unstack("post").reset_index()
    m["delta"] = m[1] - m[0]

    def est(x):
        return x.loc[x.treated == 1, "delta"].mean() - x.loc[x.treated == 0, "delta"].mean()

    effect = est(m)
    rng = np.random.default_rng(seed)
    tr, co = m[m.treated == 1], m[m.treated == 0]
    boots = [est(pd.concat([tr.sample(len(tr), replace=True, random_state=rng.integers(1e9)),
                            co.sample(len(co), replace=True, random_state=rng.integers(1e9))]))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    naive = m.loc[m.treated == 1, 1].mean() - m.loc[m.treated == 0, 1].mean()
    return {"effect": float(effect), "ci_low": float(lo), "ci_high": float(hi), "naive_post_difference": float(naive)}


def required_hotels(sd_between: float, lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Hotels per arm to detect an absolute ``lift`` in mean RevPAR (two-sided test)."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(2 * (z * sd_between / lift) ** 2))
