"""
drift.py — Generate a data drift report comparing reference and current data.
Run from project root with:
    python -m src.drift
"""

import argparse
import os
import pandas as pd
import numpy as np
from evidently import Report
from evidently.presets import DataDriftPreset

from src.utils.config import load_config
from src.preprocess import load_and_clean


def simulate_drift(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Create a slightly drifted copy of the reference data for demo purposes."""
    rng = np.random.RandomState(random_state)
    drifted = df.copy()

    if "cust_pay_sum" in drifted.columns:
        drifted["cust_pay_sum"] = drifted["cust_pay_sum"] * 1.3 + rng.normal(0, 10, len(drifted))

    if "car_age" in drifted.columns:
        drifted["car_age"] = (drifted["car_age"] * 0.7).clip(lower=0)

    if "make_match" in drifted.columns:
        mask = rng.random(len(drifted)) < 0.4
        drifted.loc[mask, "make_match"] = 1

    return drifted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--current", default=None)
    parser.add_argument("--output", default="reports/drift_report.html")
    args = parser.parse_args()

    cfg = load_config(args.config)

    reference = load_and_clean(cfg["paths"]["raw_data"])

    if args.current:
        current = pd.read_csv(args.current)
    else:
        print("No current data — simulating drift ...")
        current = simulate_drift(reference)

    report = Report([DataDriftPreset()])
    my_report = report.run(current_data=current, reference_data=reference)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    my_report.save_html(args.output)
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()