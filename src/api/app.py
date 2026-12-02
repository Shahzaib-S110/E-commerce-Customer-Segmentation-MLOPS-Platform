import logging
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flask import Flask, jsonify, request


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# FLASK APPLICATION
# --------------------------------------------------

app = Flask(__name__)


# --------------------------------------------------
# LOAD MODEL ARTIFACTS
# --------------------------------------------------

def load_model_artifacts():

    required_files = [
        MODEL_PATH,
        SCALER_PATH,
        FEATURE_COLUMNS_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required model artifact not found: {file_path}"
            )

    model = joblib.load(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

    with open(FEATURE_COLUMNS_PATH, "rb") as file:
        feature_columns = pickle.load(file)

    logger.info("Model artifacts loaded successfully.")

    return model, scaler, feature_columns


# Load artifacts when the application starts
model, scaler, feature_columns = load_model_artifacts()


# --------------------------------------------------
# HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "message": "Customer Segmentation API is running."
    }), 200


# --------------------------------------------------
# MODEL INFORMATION ENDPOINT
# --------------------------------------------------

@app.route("/model-info", methods=["GET"])
def model_info():

    return jsonify({
        "model_name": "KMeans",
        "algorithm": "K-Means Clustering",
        "number_of_clusters": int(model.n_clusters),
        "number_of_features": len(feature_columns),
        "features": feature_columns,
        "preprocessing": [
            "Log Transformation (log1p)",
            "StandardScaler"
        ]
    }), 200


# --------------------------------------------------
# PREDICTION ENDPOINT
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Check JSON request
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Request must contain a valid JSON object."
            }), 400

        # Expected format: {"features": {...}}
        customer_data = data.get("features")

        if not isinstance(customer_data, dict):
            return jsonify({
                "error": "Missing or invalid 'features' object."
            }), 400

        # Check missing features
        missing_features = [
            feature for feature in feature_columns
            if feature not in customer_data
        ]

        if missing_features:
            return jsonify({
                "error": "Missing required features.",
                "missing_features": missing_features
            }), 400

        # Check unexpected features
        extra_features = [
            feature for feature in customer_data
            if feature not in feature_columns
        ]

        if extra_features:
            return jsonify({
                "error": "Unexpected features provided.",
                "extra_features": extra_features
            }), 400

        # Arrange features in training order
        input_df = pd.DataFrame(
            [[customer_data[feature] for feature in feature_columns]],
            columns=feature_columns
        )

        # Convert values to numeric
        input_df = input_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Validate missing and invalid values
        if input_df.isnull().values.any():
            return jsonify({
                "error": "All features must contain valid numeric values."
            }), 400

        values = input_df.to_numpy(dtype=float)

        # Validate finite values
        if not np.isfinite(values).all():
            return jsonify({
                "error": "Infinite or invalid values are not allowed."
            }), 400

        # Validate non-negative values
        if (values < 0).any():
            return jsonify({
                "error": "Negative values are not allowed."
            }), 400

        # Apply the same preprocessing used during training
        X_log = np.log1p(input_df)

        X_scaled = scaler.transform(X_log)

        # Preserve feature names expected by the trained K-Means model
        X_scaled_df = pd.DataFrame(
            X_scaled,
            columns=feature_columns
        )

        # Predict customer cluster
        prediction = model.predict(X_scaled_df)

        cluster = int(prediction[0])

        logger.info(
            f"Customer assigned to Cluster {cluster}"
        )

        return jsonify({
            "status": "success",
            "prediction": {
                "cluster": cluster
            }
        }), 200

    except Exception:

        logger.exception("Prediction failed.")

        return jsonify({
            "error": "Internal server error during prediction."
        }), 500

# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    logger.info("Starting Customer Segmentation API...")

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False
    )
