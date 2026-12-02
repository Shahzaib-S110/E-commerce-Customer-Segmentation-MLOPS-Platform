import pandas as pd

from src.data.preprocess import clean_data


def test_duplicate_records_are_removed(transaction_data):

    duplicated = pd.concat(
        [transaction_data, transaction_data.iloc[[0]]],
        ignore_index=True
    )

    result = clean_data(duplicated)

    assert not result.duplicated().any()


def test_cancelled_invoices_are_removed(transaction_data):

    result = clean_data(transaction_data)

    assert not result["InvoiceNo"].str.startswith("C").any()


def test_non_positive_quantities_are_removed(transaction_data):

    result = clean_data(transaction_data)

    assert (result["Quantity"] > 0).all()


def test_non_positive_prices_are_removed(transaction_data):

    result = clean_data(transaction_data)

    assert (result["UnitPrice"] > 0).all()


def test_revenue_is_calculated_correctly(transaction_data):

    result = clean_data(transaction_data)

    expected = result["Quantity"] * result["UnitPrice"]

    pd.testing.assert_series_equal(
        result["Revenue"],
        expected,
        check_names=False
    )


def test_cleaned_data_is_sorted_by_date(transaction_data):

    result = clean_data(transaction_data)

    assert result["InvoiceDate"].is_monotonic_increasing


def test_customer_id_is_integer(transaction_data):

    result = clean_data(transaction_data)

    assert pd.api.types.is_integer_dtype(result["CustomerID"])
