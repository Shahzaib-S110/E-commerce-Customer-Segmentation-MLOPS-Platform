import logging
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

TRAINING_DATA_PATH = MODEL_DIR / "training_data.csv"

MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"

CUSTOMER_FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed" / "customer_features.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"

METRICS_PATH = REPORT_DIR / "evaluation_metrics.csv"

PROFILE_PATH = REPORT_DIR / "cluster_profiles.csv"


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Feature Columns
# --------------------------------------------------

FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "UniqueProducts",
    "TotalTransactions",
    "AverageOrderValue",
    "AverageQuantity",
]


# --------------------------------------------------
# Load Artifacts
# --------------------------------------------------

def load_artifacts():

    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            "Training data not found. Run train.py first."
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "K-Means model not found. Run train.py first."
        )

    df = pd.read_csv(TRAINING_DATA_PATH)

    model = joblib.load(MODEL_PATH)

    logger.info(f"Training data loaded: {df.shape}")

    return df, model


# --------------------------------------------------
# Evaluate Model
# --------------------------------------------------

def evaluate_model(df, model):

    logger.info("Evaluating K-Means model...")

    X = df[FEATURE_COLUMNS]

    # Generate cluster predictions
    labels = model.predict(X)

    number_of_clusters = len(set(labels))

    if number_of_clusters < 2:
        raise ValueError(
            "Clustering evaluation requires at least two clusters."
        )

    if number_of_clusters >= len(X):
        raise ValueError(
            "Not enough samples to evaluate clustering."
        )

    metrics = {
        "Silhouette Score": silhouette_score(
            X,
            labels,
        ),

        "Davies-Bouldin Index": davies_bouldin_score(
            X,
            labels,
        ),

        "Calinski-Harabasz Score": calinski_harabasz_score(
            X,
            labels,
        ),
    }

    logger.info("Model evaluation completed.")

    for metric, value in metrics.items():
        logger.info(f"{metric}: {value:.4f}")

    return metrics


# --------------------------------------------------
# Generate Cluster Profiles
# --------------------------------------------------

def generate_cluster_profiles(model):

    logger.info("Generating original-scale cluster profiles...")

    # Load original customer features
    customer_df = pd.read_csv(CUSTOMER_FEATURES_PATH)

    # Load scaled training data
    training_df = pd.read_csv(TRAINING_DATA_PATH)

    # Check that both datasets contain the same number of customers
    if len(customer_df) != len(training_df):
        raise ValueError(
            "Customer data and training data have different row counts. "
            "Cannot safely assign cluster labels."
        )

    # Generate cluster labels using the trained model
    labels = model.predict(training_df[FEATURE_COLUMNS])

    # Attach cluster labels to original customer data.
    # Both datasets preserve the same row order from train.py.
    customer_df["Cluster"] = labels

    logger.info("Cluster labels assigned successfully.")

    # Calculate average original-scale feature values
    profiles = (
        customer_df.groupby("Cluster")[FEATURE_COLUMNS]
        .mean()
        .round(2)
    )

    # Add customer counts
    profiles["CustomerCount"] = (
        customer_df.groupby("Cluster")["CustomerID"].count()
    )

    # Add customer percentages
    profiles["CustomerPercentage"] = (
        profiles["CustomerCount"] / len(customer_df) * 100
    ).round(2)

    logger.info("Cluster profiles generated successfully.")

    return profiles


# --------------------------------------------------
# Save Reports
# --------------------------------------------------

def save_reports(metrics, profiles):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save evaluation metrics
    pd.DataFrame(
        [metrics]
    ).to_csv(
        METRICS_PATH,
        index=False,
    )

    # Save cluster profiles
    profiles.to_csv(
        PROFILE_PATH,
    )

    logger.info(f"Metrics saved: {METRICS_PATH}")

    logger.info(f"Cluster profiles saved: {PROFILE_PATH}")


# --------------------------------------------------
# Main Pipeline
# --------------------------------------------------

def main():

    logger.info("Starting model evaluation pipeline...")

    # Load model and training data
    df, model = load_artifacts()

    # Calculate evaluation metrics
    metrics = evaluate_model(df, model)

    # Generate original-scale cluster profiles
    profiles = generate_cluster_profiles(model)

    # Save reports
    save_reports(metrics, profiles)

    logger.info("Model evaluation completed successfully.")


# --------------------------------------------------
# Entry Point
# --------------------------------------------------

if __name__ == "__main__":
    main()