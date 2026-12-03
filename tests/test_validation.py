import pandas as pd
import pytest

from src.data.validate import validate_dataset


def test_valid_dataset_passes_validation(
    tmp_path, valid_transactions
):

    file_path = tmp_path / "valid.csv"

    valid_transactions.to_csv(file_path, index=False)

    report = validate_dataset(file_path)

    assert report["rows"] == 4
    assert report["duplicate_records"] == 0
    assert report["invalid_dates"] == 0
    assert report["invalid_quantity_values"] == 0
    assert report["invalid_unit_prices"] == 0


def test_missing_dataset_raises_error(tmp_path):

    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        validate_dataset(file_path)


def test_missing_required_columns_raises_error(tmp_path):

    file_path = tmp_path / "invalid.csv"

    pd.DataFrame({
        "InvoiceNo": ["10001"],
        "Quantity": [2],
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(file_path)


def test_empty_dataset_raises_error(tmp_path):

    file_path = tmp_path / "empty.csv"

    columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
    ]

    pd.DataFrame(columns=columns).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_dataset(file_path)
