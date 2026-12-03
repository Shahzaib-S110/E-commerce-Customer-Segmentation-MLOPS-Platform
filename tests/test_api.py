import importlib

import pytest


api = importlib.import_module("src.api.app")


@pytest.fixture
def client():
    api.app.config["TESTING"] = True

    with api.app.test_client() as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    return {
        "features": {
            "Recency": 10,
            "Frequency": 5,
            "Monetary": 250,
            "TotalQuantity": 20,
            "UniqueProducts": 8,
            "TotalTransactions": 5,
            "AverageOrderValue": 50,
            "AverageQuantity": 4,
        }
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "healthy"
    assert "message" in data


def test_model_info_endpoint(client):
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.get_json()

    assert data["model_name"] == "KMeans"
    assert data["number_of_clusters"] == api.model.n_clusters
    assert data["number_of_features"] == len(api.feature_columns)
    assert data["features"] == api.feature_columns
    assert "preprocessing" in data


def test_predict_valid_input(client, valid_payload):
    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "success"
    assert "cluster" in data["prediction"]
    assert isinstance(data["prediction"]["cluster"], int)
    assert 0 <= data["prediction"]["cluster"] < api.model.n_clusters


def test_predict_missing_features_object(client):
    response = client.post("/predict", json={})

    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_missing_required_feature(client, valid_payload):
    del valid_payload["features"]["Monetary"]

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 400

    data = response.get_json()

    assert data["error"] == "Missing required features."
    assert "Monetary" in data["missing_features"]


def test_predict_unexpected_feature(client, valid_payload):
    valid_payload["features"]["UnknownFeature"] = 100

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 400

    data = response.get_json()

    assert data["error"] == "Unexpected features provided."
    assert "UnknownFeature" in data["extra_features"]


def test_predict_non_numeric_value(client, valid_payload):
    valid_payload["features"]["Monetary"] = "invalid"

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 400
    assert "valid numeric values" in response.get_json()["error"]


def test_predict_negative_value(client, valid_payload):
    valid_payload["features"]["Monetary"] = -100

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 400
    assert "Negative values" in response.get_json()["error"]


def test_predict_infinite_value(client, valid_payload):
    valid_payload["features"]["Monetary"] = float("inf")

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 400
    assert "Infinite or invalid values" in response.get_json()["error"]


def test_predict_invalid_json(client):
    response = client.post(
        "/predict",
        data="this is not valid JSON",
        content_type="application/json",
    )

    assert response.status_code == 400
    assert "error" in response.get_json()
