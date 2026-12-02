import pandas as pd

from src.features.build_features import build_customer_features


def test_customer_feature_generation(valid_transactions):

    result = build_customer_features(valid_transactions)

    assert len(result) == 2

    assert "CustomerID" in result.columns

    expected_features = [
        "Recency",
        "Frequency",
        "Monetary",
        "TotalQuantity",
        "UniqueProducts",
        "TotalTransactions",
        "AverageOrderValue",
        "AverageQuantity",
    ]

    for feature in expected_features:
        assert feature in result.columns


def test_recency_calculation(valid_transactions):

    result = build_customer_features(valid_transactions)

    customer_1001 = result[
        result["CustomerID"] == 1001
    ].iloc[0]

    assert customer_1001["Recency"] == 1


def test_frequency_calculation(valid_transactions):

    result = build_customer_features(valid_transactions)

    customer_1001 = result[
        result["CustomerID"] == 1001
    ].iloc[0]

    assert customer_1001["Frequency"] == 2


def test_monetary_calculation(valid_transactions):

    result = build_customer_features(valid_transactions)

    customer_1001 = result[
        result["CustomerID"] == 1001
    ].iloc[0]

    assert customer_1001["Monetary"] == 40.0


def test_average_order_value(valid_transactions):

    result = build_customer_features(valid_transactions)

    customer_1001 = result[
        result["CustomerID"] == 1001
    ].iloc[0]

    assert customer_1001["AverageOrderValue"] == 20.0


def test_no_missing_or_infinite_values(valid_transactions):

    result = build_customer_features(valid_transactions)

    assert not result.isnull().values.any()

    numeric_values = result.select_dtypes(
        include="number"
    ).to_numpy()

    import numpy as np

    assert np.isfinite(numeric_values).all()
