import logging
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_transactions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH = (
    OUTPUT_DIR / "customer_features.csv"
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
# Load Cleaned Data
# --------------------------------------------------

def load_data():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_PATH}. "
            "Run preprocess.py first."
        )

    logger.info("Loading cleaned transaction data...")

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["InvoiceDate"],
    )

    logger.info("Transaction dataset shape: %s", df.shape)

    return df


# --------------------------------------------------
# Build Customer Features
# --------------------------------------------------

def build_customer_features(df):

    logger.info("Building customer-level features...")

    # Reference date for calculating recency
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # Calculate transaction revenue if not already available
    if "Revenue" not in df.columns:
        df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    # Group transaction data by customer
    customer_features = df.groupby("CustomerID").agg(

        # Latest purchase date
        LastPurchaseDate=("InvoiceDate", "max"),

        # Number of unique invoices
        Frequency=("InvoiceNo", "nunique"),

        # Total customer spending
        Monetary=("Revenue", "sum"),

        # Total quantity purchased
        TotalQuantity=("Quantity", "sum"),

        # Number of distinct products purchased
        UniqueProducts=("StockCode", "nunique"),

        # Total number of transaction lines
        TotalTransactions=("InvoiceNo", "count"),

    ).reset_index()

    # --------------------------------------------------
    # RFM Features
    # --------------------------------------------------

    # Recency: Days since last purchase
    customer_features["Recency"] = (
        snapshot_date - customer_features["LastPurchaseDate"]
    ).dt.days

    # Average spending per order
    customer_features["AverageOrderValue"] = (
        customer_features["Monetary"]
        / customer_features["Frequency"]
    )

    # Average quantity per order
    customer_features["AverageQuantity"] = (
        customer_features["TotalQuantity"]
        / customer_features["Frequency"]
    )

    # Remove LastPurchaseDate from final ML features
    customer_features = customer_features.drop(
        columns=["LastPurchaseDate"]
    )

    # Arrange columns
    feature_columns = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "TotalQuantity",
        "UniqueProducts",
        "TotalTransactions",
        "AverageOrderValue",
        "AverageQuantity",
    ]

    customer_features = customer_features[
        feature_columns
    ]

    # Ensure valid numerical values
    customer_features = customer_features.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )

    customer_features = customer_features.dropna()

    logger.info(
        "Customer feature dataset shape: %s",
        customer_features.shape,
    )

    return customer_features


# --------------------------------------------------
# Save Customer Features
# --------------------------------------------------

def save_features(customer_features):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    customer_features.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    logger.info(
        "Customer features saved at: %s",
        OUTPUT_PATH,
    )


# --------------------------------------------------
# Main Pipeline
# --------------------------------------------------

def main():

    df = load_data()

    customer_features = build_customer_features(df)

    save_features(customer_features)

    print("\nCustomer feature engineering completed!")

    print(
        "Number of customers:",
        customer_features.shape[0],
    )

    print(
        "Number of features:",
        customer_features.shape[1] - 1,
    )

    print("\nCustomer feature sample:")

    print(customer_features.head())

    print("\nFeature statistics:")

    print(
        customer_features.drop(
            columns=["CustomerID"]
        ).describe().round(2)
    )


if __name__ == "__main__":
    main()