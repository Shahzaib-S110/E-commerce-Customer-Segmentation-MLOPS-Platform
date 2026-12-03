import logging
import os
import pickle
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "customer_features.csv"
PARAMS_PATH = PROJECT_ROOT / "params.yaml"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"
TRAINING_DATA_PATH = MODEL_DIR / "training_data.csv"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)

# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# LOAD PARAMETERS
# --------------------------------------------------

def load_parameters():

    with open(PARAMS_PATH, "r") as file:
        params = yaml.safe_load(file)

    random_state = params["random_state"]

    model_params = params["model"]

    n_clusters = model_params["n_clusters"]
    n_init = model_params["n_init"]
    max_iter = model_params["max_iter"]

    logger.info("Model parameters loaded successfully.")
    logger.info(f"Random State: {random_state}")
    logger.info(f"Number of Clusters: {n_clusters}")
    logger.info(f"Number of Initializations: {n_init}")
    logger.info(f"Maximum Iterations: {max_iter}")

    return random_state, n_clusters, n_init, max_iter


# --------------------------------------------------
# LOAD CUSTOMER DATA
# --------------------------------------------------

def load_data():

    logger.info("Loading customer features...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Customer features file not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    logger.info(f"Dataset shape: {df.shape}")

    return df


# --------------------------------------------------
# PREPARE FEATURES
# --------------------------------------------------

def prepare_features(df):

    logger.info("Preparing customer features...")

    # Exclude CustomerID from model training
    feature_columns = [
        column for column in df.columns
        if column != "CustomerID"
    ]

    X = df[feature_columns].copy()

    # Validate data
    if X.isnull().values.any():
        raise ValueError("Dataset contains missing values.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Dataset contains infinite or invalid values.")

    if (X < 0).values.any():
        raise ValueError(
            "Negative values found. Log transformation requires "
            "non-negative values."
        )

    # Log transformation
    X_log = np.log1p(X)

    # Standardization
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_log)

    X_scaled_df = pd.DataFrame(
        X_scaled,
        columns=feature_columns
    )

    logger.info("Feature preparation completed.")
    logger.info(f"Number of features: {len(feature_columns)}")

    return X_scaled_df, scaler, feature_columns


# --------------------------------------------------
# TRAIN K-MEANS MODEL
# --------------------------------------------------

def train_model(
    X_scaled,
    random_state,
    n_clusters,
    n_init,
    max_iter
):

    logger.info("Training K-Means clustering model...")

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
        max_iter=max_iter
    )

    model.fit(X_scaled)

    labels = model.labels_

    logger.info("Model training completed.")

    # Display cluster distribution
    unique, counts = np.unique(labels, return_counts=True)

    for cluster, count in zip(unique, counts):
        logger.info(
            f"Cluster {cluster}: {count} customers"
        )

    return model


# --------------------------------------------------
# SAVE MODEL AND ARTIFACTS
# --------------------------------------------------

def save_artifacts(
    model,
    scaler,
    feature_columns,
    X_scaled
):

    logger.info("Saving model artifacts...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save K-Means model
    joblib.dump(model, MODEL_PATH)

    # Save scaler
    joblib.dump(scaler, SCALER_PATH)

    # Save feature columns
    with open(FEATURE_COLUMNS_PATH, "wb") as file:
        pickle.dump(feature_columns, file)

    # Save scaled training data for evaluation
    X_scaled.to_csv(
        TRAINING_DATA_PATH,
        index=False
    )

    logger.info(f"Model saved: {MODEL_PATH}")
    logger.info(f"Scaler saved: {SCALER_PATH}")
    logger.info(f"Feature columns saved: {FEATURE_COLUMNS_PATH}")
    logger.info(f"Training data saved: {TRAINING_DATA_PATH}")


# --------------------------------------------------
# MAIN FUNCTION WITH MLFLOW
# --------------------------------------------------

def main():

    logger.info("Starting customer segmentation pipeline...")

    # Configure MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment("Customer-Segmentation")

    # Load configuration
    random_state, n_clusters, n_init, max_iter = load_parameters()

    # Start MLflow run
    with mlflow.start_run(
        run_name=f"KMeans_Clusters_{n_clusters}"
    ):

        logger.info("MLflow training run started.")

        # Log model parameters
        mlflow.log_params({
            "random_state": random_state,
            "n_clusters": n_clusters,
            "n_init": n_init,
            "max_iter": max_iter,
            "algorithm": "KMeans",
            "scaling": "StandardScaler",
            "transformation": "log1p"
        })

        # Load data
        df = load_data()

        # Prepare features
        X_scaled, scaler, feature_columns = prepare_features(df)

        # Train model
        model = train_model(
            X_scaled,
            random_state,
            n_clusters,
            n_init,
            max_iter
        )

        # Save existing artifacts
        save_artifacts(
            model,
            scaler,
            feature_columns,
            X_scaled
        )

        # Log training metrics
        mlflow.log_metric(
            "inertia",
            float(model.inertia_)
        )

        # Log cluster distribution
        unique, counts = np.unique(
            model.labels_,
            return_counts=True
        )

        for cluster, count in zip(unique, counts):

            mlflow.log_metric(
                f"cluster_{cluster}_customers",
                int(count)
            )

        # Log trained K-Means model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="kmeans_model"
        )

        # Log additional artifacts
        mlflow.log_artifact(str(SCALER_PATH))
        mlflow.log_artifact(str(FEATURE_COLUMNS_PATH))

        logger.info("MLflow parameters logged successfully.")
        logger.info("MLflow metrics logged successfully.")
        logger.info("MLflow model logged successfully.")
        logger.info("MLflow artifacts logged successfully.")

    logger.info("MLflow training run completed.")

    logger.info(
        "Customer segmentation training pipeline completed successfully."
    )


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()