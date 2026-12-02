import logging
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail.csv"

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate_dataset(data_path=DATA_PATH):

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    logger.info("Loading dataset for validation...")

    df = pd.read_csv(data_path)

    # 1. Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    logger.info("Schema validation passed.")

    # 2. Check empty dataset
    if df.empty:
        raise ValueError("Dataset is empty.")

    # 3. Check duplicate records
    duplicate_count = df.duplicated().sum()

    # 4. Check missing values
    missing_values = df.isnull().sum()

    # 5. Check numeric columns
    df["Quantity"] = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )

    df["UnitPrice"] = pd.to_numeric(
        df["UnitPrice"], errors="coerce"
    )

    # 6. Check dates
    parsed_dates = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    invalid_dates = parsed_dates.isna().sum()

    # 7. Check invalid numeric values
    invalid_quantity = df["Quantity"].isna().sum()
    invalid_price = df["UnitPrice"].isna().sum()

    # 8. Generate validation report
    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_records": int(duplicate_count),
        "missing_customer_ids": int(
            missing_values["CustomerID"]
        ),
        "missing_descriptions": int(
            missing_values["Description"]
        ),
        "invalid_dates": int(invalid_dates),
        "invalid_quantity_values": int(invalid_quantity),
        "invalid_unit_prices": int(invalid_price),
    }

    logger.info("Validation Report:")

    for key, value in report.items():
        logger.info("%s: %s", key, value)

    logger.info("Dataset validation completed.")

    return report


# --------------------------------------------------
# Entry Point
# --------------------------------------------------

if __name__ == "__main__":
    validate_dataset()