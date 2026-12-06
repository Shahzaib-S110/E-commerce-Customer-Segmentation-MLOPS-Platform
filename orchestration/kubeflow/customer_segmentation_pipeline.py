from kfp import compiler, dsl
from kfp.dsl import Artifact, Dataset, Input, Output


PIPELINE_IMAGE = "customer-segmentation-pipeline:0.1.0"


# --------------------------------------------------
# 1. DATA INGESTION
# --------------------------------------------------

@dsl.component(base_image=PIPELINE_IMAGE)
def ingest_data(
    dataset_zip_uri: str,
    raw_csv: Output[Dataset],
):
    import shutil
    import subprocess
    import sys
    import urllib.request
    from pathlib import Path

    project = Path("/app")
    raw_dir = project / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    local_zip = raw_dir / "data.zip"

    if dataset_zip_uri.startswith(("http://", "https://")):
        # Supports public URLs and time-limited pre-signed URLs.
        with urllib.request.urlopen(dataset_zip_uri, timeout=60) as response:
            with open(local_zip, "wb") as destination:
                shutil.copyfileobj(response, destination)

    elif dataset_zip_uri.startswith("file://"):
        source = Path(dataset_zip_uri[7:])
        if not source.is_file():
            raise FileNotFoundError(f"Dataset ZIP not found: {source}")
        shutil.copy2(source, local_zip)

    else:
        # Absolute path must be mounted and accessible inside the pod.
        source = Path(dataset_zip_uri)
        if not source.is_file():
            raise FileNotFoundError(
                f"Dataset ZIP path is not accessible: {source}"
            )
        shutil.copy2(source, local_zip)

    if not local_zip.is_file() or local_zip.stat().st_size == 0:
        raise ValueError("Dataset ZIP is missing or empty.")

    subprocess.run(
        [sys.executable, "src/data/ingest.py"],
        cwd=project,
        check=True,
    )

    generated_csv = raw_dir / "online_retail.csv"

    if not generated_csv.exists():
        raise FileNotFoundError("Ingestion did not generate online_retail.csv")

    Path(raw_csv.path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(generated_csv, raw_csv.path)


# --------------------------------------------------
# 2. DATA VALIDATION
# --------------------------------------------------

@dsl.component(base_image=PIPELINE_IMAGE)
def validate_data(
    raw_csv: Input[Dataset],
    validation_report: Output[Artifact],
):
    import json
    import shutil
    from pathlib import Path

    from src.data.validate import validate_dataset

    project = Path("/app")
    raw_dir = project / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    input_path = raw_dir / "online_retail.csv"
    shutil.copy2(raw_csv.path, input_path)

    report = validate_dataset(input_path)

    Path(validation_report.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(validation_report.path, "w") as file:
        json.dump(report, file, indent=4)


# --------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------

@dsl.component(base_image=PIPELINE_IMAGE)
def preprocess_data(
    raw_csv: Input[Dataset],
    validation_report: Input[Artifact],
    cleaned_csv: Output[Dataset],
):
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    project = Path("/app")

    # Ensure the validation task completed and produced its report.
    if not Path(validation_report.path).is_file():
        raise FileNotFoundError(
            "Validation report is missing. Preprocessing cannot continue."
        )

    raw_dir = project / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        raw_csv.path,
        raw_dir / "online_retail.csv",
    )

    subprocess.run(
        [sys.executable, "src/data/preprocess.py"],
        cwd=project,
        check=True,
    )

    result = project / "data/processed/cleaned_transactions.csv"

    if not result.exists():
        raise FileNotFoundError("Preprocessing output was not generated.")

    Path(cleaned_csv.path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(result, cleaned_csv.path)


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

@dsl.component(base_image=PIPELINE_IMAGE)
def build_customer_features(
    cleaned_csv: Input[Dataset],
    customer_features: Output[Dataset],
):
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    project = Path("/app")
    processed_dir = project / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        cleaned_csv.path,
        processed_dir / "cleaned_transactions.csv",
    )

    subprocess.run(
        [sys.executable, "src/features/build_features.py"],
        cwd=project,
        check=True,
    )

    result = processed_dir / "customer_features.csv"

    if not result.exists():
        raise FileNotFoundError("Customer features were not generated.")

    Path(customer_features.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(result, customer_features.path)


# --------------------------------------------------
# 5. MODEL TRAINING
# --------------------------------------------------

@dsl.component(base_image=PIPELINE_IMAGE)
def train_model(
    customer_features: Input[Dataset],
    mlflow_tracking_uri: str,
    model_bundle: Output[Artifact],
    training_data: Output[Dataset],
):
    import os
    import shutil
    import subprocess
    import sys
    import tarfile
    from pathlib import Path

    if not mlflow_tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI must be provided.")

    project = Path("/app")
    processed_dir = project / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        customer_features.path,
        processed_dir / "customer_features.csv",
    )

    environment = os.environ.copy()
    environment["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri

    subprocess.run(
        [sys.executable, "src/models/train.py"],
        cwd=project,
        env=environment,
        check=True,
    )

    model_dir = project / "artifacts" / "models"

    required_files = [
        "kmeans_model.pkl",
        "scaler.pkl",
        "feature_columns.pkl",
        "training_data.csv",
    ]

    for filename in required_files:
        if not (model_dir / filename).exists():
            raise FileNotFoundError(
                f"Training artifact missing: {filename}"
            )

    Path(model_bundle.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tarfile.open(model_bundle.path, "w:gz") as archive:
        for filename in required_files[:3]:
            archive.add(
                model_dir / filename,
                arcname=filename,
            )

    Path(training_data.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        model_dir / "training_data.csv",
        training_data.path,
    )


# --------------------------------------------------
# 6. MODEL EVALUATION
# --------------------------------------------------

@dsl.component(base_image=PIPELINE_IMAGE)
def evaluate_model(
    customer_features: Input[Dataset],
    model_bundle: Input[Artifact],
    training_data: Input[Dataset],
    mlflow_tracking_uri: str,
    evaluation_metrics: Output[Dataset],
    cluster_profiles: Output[Dataset],
):
    import os
    import shutil
    import subprocess
    import sys
    import tarfile
    from pathlib import Path

    if not mlflow_tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI must be provided.")

    project = Path("/app")

    model_dir = project / "artifacts" / "models"
    processed_dir = project / "data" / "processed"

    model_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(model_bundle.path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (model_dir / member.name).resolve()

            if not target.is_relative_to(model_dir.resolve()):
                raise ValueError(
                    f"Unsafe model archive path: {member.name}"
                )

        archive.extractall(model_dir)

    shutil.copy2(
        training_data.path,
        model_dir / "training_data.csv",
    )

    shutil.copy2(
        customer_features.path,
        processed_dir / "customer_features.csv",
    )

    environment = os.environ.copy()
    environment["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri

    subprocess.run(
        [sys.executable, "src/models/evaluate.py"],
        cwd=project,
        env=environment,
        check=True,
    )

    reports_dir = project / "reports"

    metrics_file = reports_dir / "evaluation_metrics.csv"
    profiles_file = reports_dir / "cluster_profiles.csv"

    if not metrics_file.exists() or not profiles_file.exists():
        raise FileNotFoundError("Evaluation reports were not generated.")

    Path(evaluation_metrics.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Path(cluster_profiles.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(metrics_file, evaluation_metrics.path)
    shutil.copy2(profiles_file, cluster_profiles.path)


# --------------------------------------------------
# COMPLETE KUBEFLOW PIPELINE
# --------------------------------------------------

@dsl.pipeline(
    name="customer-segmentation-pipeline",
    description=(
        "End-to-end customer segmentation pipeline "
        "using ingestion, validation, preprocessing, "
        "feature engineering, K-Means training and evaluation."
    ),
)
def customer_segmentation_pipeline(
    dataset_zip_uri: str,
    mlflow_tracking_uri: str = "http://172.17.0.1:5050",
):

    ingestion = ingest_data(
        dataset_zip_uri=dataset_zip_uri,
    )

    validation = validate_data(
        raw_csv=ingestion.outputs["raw_csv"],
    )

    preprocessing = preprocess_data(
        raw_csv=ingestion.outputs["raw_csv"],
        validation_report=validation.outputs["validation_report"],
    )

    features = build_customer_features(
        cleaned_csv=preprocessing.outputs["cleaned_csv"],
    )

    training = train_model(
        customer_features=features.outputs["customer_features"],
        mlflow_tracking_uri=mlflow_tracking_uri,
    )

    training.set_caching_options(enable_caching=False)

    evaluation = evaluate_model(
        customer_features=features.outputs["customer_features"],
        model_bundle=training.outputs["model_bundle"],
        training_data=training.outputs["training_data"],
        mlflow_tracking_uri=mlflow_tracking_uri,
    )

    evaluation.set_caching_options(enable_caching=False)


# --------------------------------------------------
# COMPILE PIPELINE
# --------------------------------------------------

if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=customer_segmentation_pipeline,
        package_path="orchestration/kubeflow/customer_segmentation_pipeline.yaml",
    )
