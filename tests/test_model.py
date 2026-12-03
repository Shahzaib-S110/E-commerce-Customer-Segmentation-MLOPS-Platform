import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_blobs

from src.models import train, evaluate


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


@pytest.fixture
def customer_features():
    """Create a small positive customer dataset for testing."""
    rng = np.random.default_rng(42)

    data = rng.lognormal(
        mean=2.0,
        sigma=0.7,
        size=(40, len(FEATURE_COLUMNS)),
    )

    df = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    df.insert(0, "CustomerID", range(1001, 1041))

    return df


@pytest.fixture
def clustered_data():
    """Create synthetic data with two clearly separated clusters."""
    X, _ = make_blobs(
        n_samples=40,
        centers=2,
        n_features=len(FEATURE_COLUMNS),
        cluster_std=0.5,
        random_state=42,
    )

    return pd.DataFrame(X, columns=FEATURE_COLUMNS)


def test_prepare_features_excludes_customer_id(customer_features):
    X_scaled, scaler, feature_columns = train.prepare_features(
        customer_features
    )

    assert "CustomerID" not in feature_columns
    assert list(X_scaled.columns) == FEATURE_COLUMNS
    assert X_scaled.shape == (40, 8)
    assert scaler is not None
    assert np.isfinite(X_scaled.to_numpy()).all()


def test_prepare_features_rejects_missing_values(customer_features):
    customer_features.loc[0, "Monetary"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        train.prepare_features(customer_features)


def test_prepare_features_rejects_negative_values(customer_features):
    customer_features.loc[0, "Monetary"] = -10

    with pytest.raises(ValueError, match="Negative values"):
        train.prepare_features(customer_features)


def test_train_model_creates_two_clusters(clustered_data):
    model = train.train_model(
        clustered_data,
        random_state=42,
        n_clusters=2,
        n_init=10,
        max_iter=300,
    )

    predictions = model.predict(clustered_data)

    assert model.n_clusters == 2
    assert len(predictions) == len(clustered_data)
    assert set(predictions) == {0, 1}


def test_evaluate_model_returns_valid_metrics(clustered_data):
    model = train.train_model(
        clustered_data,
        random_state=42,
        n_clusters=2,
        n_init=10,
        max_iter=300,
    )

    metrics = evaluate.evaluate_model(clustered_data, model)

    expected_metrics = {
        "Silhouette Score",
        "Davies-Bouldin Index",
        "Calinski-Harabasz Score",
    }

    assert set(metrics.keys()) == expected_metrics

    for value in metrics.values():
        assert np.isfinite(value)


def test_evaluate_model_rejects_single_cluster(clustered_data):
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=1, random_state=42, n_init=10)
    model.fit(clustered_data)

    with pytest.raises(ValueError, match="at least two clusters"):
        evaluate.evaluate_model(clustered_data, model)


def test_save_and_load_model_artifacts(
    clustered_data,
    tmp_path,
    monkeypatch,
):
    X_scaled = clustered_data.copy()

    model = train.train_model(
        X_scaled,
        random_state=42,
        n_clusters=2,
        n_init=10,
        max_iter=300,
    )

    model_dir = tmp_path / "models"

    monkeypatch.setattr(train, "MODEL_DIR", model_dir)
    monkeypatch.setattr(train, "MODEL_PATH", model_dir / "kmeans_model.pkl")
    monkeypatch.setattr(train, "SCALER_PATH", model_dir / "scaler.pkl")
    monkeypatch.setattr(
        train,
        "FEATURE_COLUMNS_PATH",
        model_dir / "feature_columns.pkl",
    )
    monkeypatch.setattr(
        train,
        "TRAINING_DATA_PATH",
        model_dir / "training_data.csv",
    )

    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_scaled)

    train.save_artifacts(
        model,
        scaler,
        FEATURE_COLUMNS,
        X_scaled,
    )

    assert (model_dir / "kmeans_model.pkl").exists()
    assert (model_dir / "scaler.pkl").exists()
    assert (model_dir / "feature_columns.pkl").exists()
    assert (model_dir / "training_data.csv").exists()

    import joblib

    loaded_model = joblib.load(model_dir / "kmeans_model.pkl")
    loaded_scaler = joblib.load(model_dir / "scaler.pkl")

    assert loaded_model.n_clusters == 2
    assert loaded_scaler.n_features_in_ == 8


def test_generate_cluster_profiles(
    customer_features,
    tmp_path,
    monkeypatch,
):
    X_scaled, scaler, feature_columns = train.prepare_features(
        customer_features
    )

    model = train.train_model(
        X_scaled,
        random_state=42,
        n_clusters=2,
        n_init=10,
        max_iter=300,
    )

    customer_path = tmp_path / "customer_features.csv"
    training_path = tmp_path / "training_data.csv"

    customer_features.to_csv(customer_path, index=False)
    X_scaled.to_csv(training_path, index=False)

    monkeypatch.setattr(
        evaluate,
        "CUSTOMER_FEATURES_PATH",
        customer_path,
    )
    monkeypatch.setattr(
        evaluate,
        "TRAINING_DATA_PATH",
        training_path,
    )

    profiles = evaluate.generate_cluster_profiles(model)

    assert len(profiles) == 2
    assert "CustomerCount" in profiles.columns
    assert "CustomerPercentage" in profiles.columns
    assert profiles["CustomerCount"].sum() == len(customer_features)
    assert np.isfinite(profiles.to_numpy()).all()
