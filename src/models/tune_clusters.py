import logging
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAINING_DATA_PATH = (
    PROJECT_ROOT / "artifacts" / "models" / "training_data.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"

OUTPUT_PATH = REPORT_DIR / "cluster_tuning_results.csv"

PLOT_PATH = REPORT_DIR / "optimal_clusters.png"

K_VALUES = range(2, 11)

RANDOM_STATE = 42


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

    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            "Training data not found. Run train.py first."
        )

    df = pd.read_csv(TRAINING_DATA_PATH)

    feature_columns = [
        "Recency",
        "Frequency",
        "Monetary",
        "TotalQuantity",
        "UniqueProducts",
        "TotalTransactions",
        "AverageOrderValue",
        "AverageQuantity",
    ]

    X = df[feature_columns]

    return X


# --------------------------------------------------
# Test Different Cluster Counts
# --------------------------------------------------

def tune_clusters(X):

    results = []

    logger.info("Starting K-Means cluster tuning...")

    for k in K_VALUES:

        logger.info("Testing K = %s", k)

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10,
            max_iter=300,
        )

        labels = model.fit_predict(X)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette Score": silhouette_score(X, labels),
            "Davies-Bouldin Index": davies_bouldin_score(
                X, labels
            ),
            "Calinski-Harabasz Score": calinski_harabasz_score(
                X, labels
            ),
        })

    results_df = pd.DataFrame(results)

    return results_df


# --------------------------------------------------
# Plot Results
# --------------------------------------------------

def plot_results(results_df):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Elbow Method
    axes[0, 0].plot(
        results_df["K"],
        results_df["Inertia"],
        marker="o",
    )

    axes[0, 0].set_title("Elbow Method")
    axes[0, 0].set_xlabel("Number of Clusters (K)")
    axes[0, 0].set_ylabel("Inertia")

    # Silhouette Score
    axes[0, 1].plot(
        results_df["K"],
        results_df["Silhouette Score"],
        marker="o",
    )

    axes[0, 1].set_title("Silhouette Score")
    axes[0, 1].set_xlabel("Number of Clusters (K)")
    axes[0, 1].set_ylabel("Score")

    # Davies-Bouldin Index
    axes[1, 0].plot(
        results_df["K"],
        results_df["Davies-Bouldin Index"],
        marker="o",
    )

    axes[1, 0].set_title("Davies-Bouldin Index")
    axes[1, 0].set_xlabel("Number of Clusters (K)")
    axes[1, 0].set_ylabel("Index")

    # Calinski-Harabasz Score
    axes[1, 1].plot(
        results_df["K"],
        results_df["Calinski-Harabasz Score"],
        marker="o",
    )

    axes[1, 1].set_title("Calinski-Harabasz Score")
    axes[1, 1].set_xlabel("Number of Clusters (K)")
    axes[1, 1].set_ylabel("Score")

    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    logger.info("Tuning plot saved at: %s", PLOT_PATH)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    X = load_data()

    results_df = tune_clusters(X)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    plot_results(results_df)

    print("\nCLUSTER TUNING RESULTS")
    print("=" * 70)

    print(results_df.round(4).to_string(index=False))

    # Best K according to Silhouette Score
    best_k = int(
        results_df.loc[
            results_df["Silhouette Score"].idxmax(),
            "K",
        ]
    )

    print("\nBest K according to Silhouette Score:", best_k)

    print("\nResults saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    main()