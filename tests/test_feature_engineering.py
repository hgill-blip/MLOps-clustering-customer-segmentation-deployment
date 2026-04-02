import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from feature_engineering import build_features


def test_build_features_basic():
    df = pd.DataFrame({
        "service_date": ["2024-06-01", "2024-01-01", "2023-03-01"],
        "sale_date": ["2020-01-01", "2020-01-01", "2022-01-01"],
        "customer_pay": [1, 0, 1],
        "warranty_pay": [0, 1, 0],
        "year": [2020, 2020, 2022],
        "make": ["HOND", "HOND", "FORD"],
        "model": ["Civic", "Civic", "F150"],
        "vin": ["V1", "V1", "V2"],
        "loyalty_card": ["Yes", "No", "No"],
        "cost": [100, 200, 300],
        "appointment": [1, 0, 1],
        "mileage": [50000, 52000, 30000],
        "dealer_name": ["Go Honda", "Go Honda", "Kentwood Ford"],
        "distance": [10.0, 20.0, 15.0],
    })

    feature_cols = [
        "appointment_count",
        "car_age",
        "make_match",
        "mean_distance",
        "app_freq",
        "anytime_loyal",
    ]

    #features = build_features(df, feature_cols)
    features = build_features(df, feature_cols, id_cols=["vin"])


    assert "appointment_count" in features.columns
    assert "car_age" in features.columns
    assert "make_match" in features.columns
    assert "mean_distance" in features.columns
    assert "app_freq" in features.columns
    assert "anytime_loyal" in features.columns

    assert len(features) == 2
    assert (features["appointment_count"] >= 1).all()
    assert (features["car_age"] >= 0).all()