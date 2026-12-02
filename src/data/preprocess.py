import logging
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "online_retail.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH = (
    PROCESSED_DIR / "cleaned_transactions.csv"
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Load Data
# --------------------------------------------------

def load_data():

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    logger.info("Loading raw dataset...")

    df = pd.read_csv(RAW_DATA_PATH)

    logger.info("Original dataset shape: %s", df.shape)

    return df


# --------------------------------------------------
# Data Cleaning
# --------------------------------------------------

def clean_data(df):

    logger.info("Starting data cleaning...")

    original_rows = len(df)

    # 1. Remove duplicate records
    df = df.drop_duplicates().copy()

    logger.info(
        "Removed duplicate records: %s",
        original_rows - len(df),
    )

    # 2. Remove records with missing essential values
    required_fields = [
        "InvoiceNo",
        "StockCode",
        "InvoiceDate",
        "Quantity",
        "UnitPrice",
        "CustomerID",
    ]

    df = df.dropna(
        subset=required_fields
    ).copy()

    # 3. Convert data types
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce",
    )

    df["Quantity"] = pd.to_numeric(
        df["Quantity"],
        errors="coerce",
    )

    df["UnitPrice"] = pd.to_numeric(
        df["UnitPrice"],
        errors="coerce",
    )

    df["CustomerID"] = pd.to_numeric(
        df["CustomerID"],
        errors="coerce",
    )

    # Remove rows with invalid converted values
    df = df.dropna(
        subset=[
            "InvoiceDate",
            "Quantity",
            "UnitPrice",
            "CustomerID",
        ]
    ).copy()

    # 4. Convert CustomerID to integer
    df["CustomerID"] = df["CustomerID"].astype("int64")

    # 5. Remove cancelled invoices
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)

    cancelled_mask = (
        df["InvoiceNo"].str.startswith("C", na=False)
    )

    cancelled_count = cancelled_mask.sum()

    df = df.loc[~cancelled_mask].copy()

    logger.info(
        "Removed cancelled invoice records: %s",
        cancelled_count,
    )

    # 6. Remove non-positive quantities
    invalid_quantity_count = (df["Quantity"] <= 0).sum()

    df = df.loc[df["Quantity"] > 0].copy()

    # 7. Remove non-positive unit prices
    invalid_price_count = (df["UnitPrice"] <= 0).sum()

    df = df.loc[df["UnitPrice"] > 0].copy()

    logger.info(
        "Removed non-positive quantities: %s",
        invalid_quantity_count,
    )

    logger.info(
        "Removed non-positive unit prices: %s",
        invalid_price_count,
    )

    # 8. Remove rows with missing descriptions or countries
    df = df.dropna(
        subset=["Description", "Country"]
    ).copy()

    # 9. Calculate revenue
    df["Revenue"] = (
        df["Quantity"] * df["UnitPrice"]
    )

    # 10. Sort transactions by date
    df = df.sort_values(
        by="InvoiceDate"
    ).reset_index(drop=True)

    logger.info("Data cleaning completed.")
    logger.info("Cleaned dataset shape: %s", df.shape)

    return df


# --------------------------------------------------
# Save Processed Data
# --------------------------------------------------

def save_data(df):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    logger.info(
        "Cleaned dataset saved at: %s",
        OUTPUT_PATH,
    )


# --------------------------------------------------
# Main Pipeline
# --------------------------------------------------

def preprocess_data():

    df = load_data()

    cleaned_df = clean_data(df)

    save_data(cleaned_df)

    return cleaned_df


if __name__ == "__main__":

    cleaned_df = preprocess_data()

    print("\nPreprocessing completed successfully!")

    print("Final shape:", cleaned_df.shape)

    print("\nSample records:")

    print(cleaned_df.head())