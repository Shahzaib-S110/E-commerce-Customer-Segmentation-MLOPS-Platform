import logging
import os
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flask import Flask, jsonify, request, Response, g

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)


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
# PROMETHEUS METRICS
# --------------------------------------------------

HTTP_REQUESTS = Counter(
    "api_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

HTTP_REQUEST_DURATION = Histogram(
    "api_http_request_duration_seconds",
    "HTTP request processing duration in seconds",
    ["method", "endpoint"]
)

PREDICTIONS_TOTAL = Counter(
    "api_predictions_total",
    "Total successful customer predictions",
    ["cluster"]
)

PREDICTION_ERRORS_TOTAL = Counter(
    "api_prediction_errors_total",
    "Total failed customer prediction requests"
)


# --------------------------------------------------
# REQUEST MONITORING MIDDLEWARE
# --------------------------------------------------

@app.before_request
def start_request_timer():

    if request.endpoint != "metrics":
        g.start_time = time.perf_counter()


@app.after_request
def record_request_metrics(response):

    # Exclude Prometheus scraping requests
    if request.endpoint != "metrics":

        duration = time.perf_counter() - g.start_time

        # Total HTTP requests
        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=request.endpoint or "unknown",
            status=str(response.status_code)
        ).inc()

        # HTTP request processing duration
        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=request.endpoint or "unknown"
        ).observe(duration)

        # Count unsuccessful prediction requests
        if (
            request.endpoint == "predict"
            and response.status_code >= 400
        ):
            PREDICTION_ERRORS_TOTAL.inc()

    return response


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

    # Select the model source through environment configuration.
    model_source = os.getenv("MODEL_SOURCE", "mlflow").strip().lower()

    if model_source == "mlflow":
        import mlflow

        model = mlflow.sklearn.load_model(
            "models:/customer-segmentation-kmeans@production"
        )

    elif model_source == "local":
        model = joblib.load(MODEL_PATH)

    else:
        raise ValueError(
            "Invalid MODEL_SOURCE. Choose 'mlflow' or 'local'."
        )

    # Load preprocessing artifacts
    scaler = joblib.load(SCALER_PATH)

    with open(FEATURE_COLUMNS_PATH, "rb") as file:

        feature_columns = pickle.load(file)

    logger.info("Model artifacts loaded successfully.")

    return model, scaler, feature_columns


# Load artifacts when application starts
model, scaler, feature_columns = load_model_artifacts()


# --------------------------------------------------
# PROMETHEUS METRICS ENDPOINT
# --------------------------------------------------

@app.route("/metrics", methods=["GET"])
def metrics():

    return Response(
        generate_latest(),
        mimetype=CONTENT_TYPE_LATEST
    )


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

        # ------------------------------------------
        # CHECK JSON REQUEST
        # ------------------------------------------

        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({

                "error": "Request must contain a valid JSON object."

            }), 400

        # Expected format:
        # {"features": {...}}

        customer_data = data.get("features")

        if not isinstance(customer_data, dict):

            return jsonify({

                "error": "Missing or invalid 'features' object."

            }), 400

        # ------------------------------------------
        # CHECK MISSING FEATURES
        # ------------------------------------------

        missing_features = [

            feature

            for feature in feature_columns

            if feature not in customer_data

        ]

        if missing_features:

            return jsonify({

                "error": "Missing required features.",

                "missing_features": missing_features

            }), 400

        # ------------------------------------------
        # CHECK UNEXPECTED FEATURES
        # ------------------------------------------

        extra_features = [

            feature

            for feature in customer_data

            if feature not in feature_columns

        ]

        if extra_features:

            return jsonify({

                "error": "Unexpected features provided.",

                "extra_features": extra_features

            }), 400

        # ------------------------------------------
        # ARRANGE FEATURES IN TRAINING ORDER
        # ------------------------------------------

        input_df = pd.DataFrame(

            [[customer_data[feature] for feature in feature_columns]],

            columns=feature_columns

        )

        # ------------------------------------------
        # CONVERT VALUES TO NUMERIC
        # ------------------------------------------

        input_df = input_df.apply(

            pd.to_numeric,

            errors="coerce"

        )

        # ------------------------------------------
        # VALIDATE MISSING AND INVALID VALUES
        # ------------------------------------------

        if input_df.isnull().values.any():

            return jsonify({

                "error": "All features must contain valid numeric values."

            }), 400

        values = input_df.to_numpy(dtype=float)

        # ------------------------------------------
        # VALIDATE FINITE VALUES
        # ------------------------------------------

        if not np.isfinite(values).all():

            return jsonify({

                "error": "Infinite or invalid values are not allowed."

            }), 400

        # ------------------------------------------
        # VALIDATE NON-NEGATIVE VALUES
        # ------------------------------------------

        if (values < 0).any():

            return jsonify({

                "error": "Negative values are not allowed."

            }), 400

        # ------------------------------------------
        # APPLY TRAINING PREPROCESSING
        # ------------------------------------------

        # Log transformation
        X_log = np.log1p(input_df)

        # Standard scaling
        X_scaled = scaler.transform(X_log)

        # Preserve feature names expected by model
        X_scaled_df = pd.DataFrame(

            X_scaled,

            columns=feature_columns

        )

        # ------------------------------------------
        # MODEL PREDICTION
        # ------------------------------------------

        prediction = model.predict(X_scaled_df)

        cluster = int(prediction[0])

        # ------------------------------------------
        # RECORD SUCCESSFUL PREDICTION METRIC
        # ------------------------------------------

        PREDICTIONS_TOTAL.labels(

            cluster=str(cluster)

        ).inc()

        logger.info(

            f"Customer assigned to Cluster {cluster}"

        )

        # ------------------------------------------
        # RETURN PREDICTION
        # ------------------------------------------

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