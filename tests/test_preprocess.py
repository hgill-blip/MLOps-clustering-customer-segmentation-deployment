"""Minimal tests for the preprocessing module."""

import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocess import load_and_clean


def _make_sample_csv(tmp_path):
    data = {
        "service_date": ["2021-01-10", "2021-01-10", "2019-05-01", "2022-03-15"],
        "sale_date": ["2010-08-12", "2010-08-12", "2010-08-12", "2010-08-12"],
        "customer_pay": [0, 0, 1, 1],
        "warranty_pay": [0, 0, 0, 1],
        "year": [2021, 2021, 2021, 2021],
        "make": ["HONDA", "HONDA", "RAMT", "MLT"],
        "model": ["ROGUE", "ROGUE", "ROGUE", "ROGUE"],
        "vin": ["V1", "V1", "V2", "V3"],
        "loyalty_card": ["Yes", "Yes", "Yes", None],
        "cost": ["100-200", "100-200", "200-300", "300-400"],
        "appointment": [1, 1, 1, 1],
        "mileage": [10000, 10000, 20000, 30000],
        "dealer_name": ["Go Honda", "Go Honda", "Go Honda", "Go Honda"],
        "distance": [5.0, 5.0, 10.0, 15.0],
    }
    path = tmp_path / "sample.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    return str(path)


def test_load_and_clean_removes_duplicates(tmp_path):
    path = _make_sample_csv(tmp_path)
    df = load_and_clean(path)
    assert len(df) == 1


def test_load_and_clean_filters_date_range(tmp_path):
    path = _make_sample_csv(tmp_path)
    df = load_and_clean(path)
    assert (df["service_date"] >= pd.Timestamp("2020-01-01")).all()
    assert (df["service_date"] <= pd.Timestamp("2024-12-31")).all()


def test_load_and_clean_drops_nulls_in_required_columns(tmp_path):
    path = _make_sample_csv(tmp_path)
    df = load_and_clean(path)
    assert df["loyalty_card"].isna().sum() == 0
    assert df["cost"].isna().sum() == 0


def test_load_and_clean_converts_cost_to_numeric_value(tmp_path):
    path = _make_sample_csv(tmp_path)
    df = load_and_clean(path)
    assert pd.api.types.is_numeric_dtype(df["cost"])
    assert df.iloc[0]["cost"] == 150


def test_load_and_clean_fixes_make_names(tmp_path):
    path = _make_sample_csv(tmp_path)
    df = load_and_clean(path)
    assert df.iloc[0]["make"] == "HOND"

