import pandas as pd
import pytest


@pytest.fixture
def transaction_data():

    return pd.DataFrame({
        "InvoiceNo": [
            "536365",
            "536366",
            "536367",
            "536368",
            "C536369",
            "536370",
        ],
        "StockCode": [
            "85123A",
            "71053",
            "84406B",
            "84029G",
            "85099B",
            "85123A",
        ],
        "Description": [
            "Product A",
            "Product B",
            "Product C",
            "Product D",
            "Product E",
            "Product A",
        ],
        "Quantity": [2, 3, 1, 0, 5, -1],
        "InvoiceDate": [
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
            "2025-01-04",
            "2025-01-05",
            "2025-01-06",
        ],
        "UnitPrice": [10.0, 5.0, 20.0, 10.0, 5.0, 10.0],
        "CustomerID": [1001, 1002, 1001, 1003, 1004, 1005],
        "Country": [
            "United Kingdom",
            "United Kingdom",
            "France",
            "Germany",
            "France",
            "Germany",
        ],
    })


@pytest.fixture
def valid_transactions():

    return pd.DataFrame({
        "InvoiceNo": ["10001", "10002", "10003", "10004"],
        "StockCode": ["A", "B", "A", "C"],
        "Description": [
            "Product A",
            "Product B",
            "Product A",
            "Product C",
        ],
        "Quantity": [2, 3, 1, 4],
        "InvoiceDate": pd.to_datetime([
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
            "2025-01-02",
        ]),
        "UnitPrice": [10.0, 5.0, 20.0, 5.0],
        "CustomerID": [1001, 1002, 1001, 1002],
        "Country": [
            "United Kingdom",
            "France",
            "United Kingdom",
            "France",
        ],
    })