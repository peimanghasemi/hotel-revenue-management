"""Daily Airflow DAG: check data, retrain weekly, publish nightly price recommendations.

Deploy by copying this file to the Airflow ``dags/`` folder of an environment
where the ``hrm`` package is installed (for example Amazon MWAA). Paths are
read from Airflow Variables so that the same DAG runs in staging and production.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from airflow.decorators import dag, task
from airflow.models import Variable


@dag(schedule="0 3 * * *", start_date=datetime(2026, 1, 1), catchup=False,
     default_args={"retries": 2, "retry_delay": timedelta(minutes=10)}, tags=["revenue-management"])
def hotel_pricing():
    @task
    def load_and_check() -> str:
        from hrm.quality import check_bookings
        path = Variable.get("bookings_path")
        warnings = check_bookings(pd.read_parquet(path))
        if warnings:
            print("data quality warnings:", warnings)
        return path

    @task
    def retrain_if_monday(path: str) -> str:
        from hrm.pipeline import train
        model_dir = Variable.get("model_dir")
        if datetime.utcnow().weekday() == 0:
            train(pd.read_parquet(path), model_dir)
        return model_dir

    @task
    def publish_prices(path: str, model_dir: str) -> None:
        from hrm.pipeline import recommend
        night = (datetime.utcnow() + timedelta(days=1)).strftime("%Y-%m-%d")
        recommend(pd.read_parquet(path), model_dir, night).to_parquet(
            f"{Variable.get('recommendations_path')}/{night}.parquet")

    path = load_and_check()
    publish_prices(path, retrain_if_monday(path))


hotel_pricing()
