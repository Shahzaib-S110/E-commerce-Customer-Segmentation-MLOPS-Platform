import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator


logger = logging.getLogger(__name__)


def trigger_kubeflow_pipeline(**context):
    """
    Submit the compiled customer segmentation pipeline to Kubeflow
    and wait for its execution to finish.
    """

    from kfp import Client

    endpoint = os.environ.get("KFP_ENDPOINT")
    pipeline_package = os.environ.get(
        "KFP_PIPELINE_PACKAGE",
        "/opt/airflow/pipelines/customer_segmentation_pipeline.yaml",
    )
    dataset_zip_uri = os.environ.get("DATASET_ZIP_URI")
    mlflow_tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        "http://172.17.0.1:5050",
    )

    namespace = os.environ.get("KFP_NAMESPACE")
    experiment_name = os.environ.get(
        "KFP_EXPERIMENT_NAME",
        "Customer Segmentation",
    )
    timeout_seconds = int(
        os.environ.get("KFP_RUN_TIMEOUT_SECONDS", "21600")
    )

    if not endpoint:
        raise ValueError("KFP_ENDPOINT environment variable is required.")

    if not dataset_zip_uri:
        raise ValueError("DATASET_ZIP_URI environment variable is required.")

    package_path = Path(pipeline_package)

    if not package_path.is_file():
        raise FileNotFoundError(
            f"Kubeflow pipeline package not found: {package_path}"
        )

    if not mlflow_tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI cannot be empty.")

    client_options = {"host": endpoint}

    if namespace:
        client_options["namespace"] = namespace

    client = Client(**client_options)

    airflow_run_id = context["run_id"]
    safe_run_id = re.sub(r"[^a-zA-Z0-9-]+", "-", airflow_run_id)
    run_name = f"customer-segmentation-{safe_run_id}"[:120]

    arguments = {
        "dataset_zip_uri": dataset_zip_uri,
        "mlflow_tracking_uri": mlflow_tracking_uri,
    }

    logger.info("Submitting Kubeflow pipeline: %s", package_path)
    logger.info("Kubeflow endpoint: %s", endpoint)
    logger.info("MLflow tracking URI: %s", mlflow_tracking_uri)

    submitted_run = client.create_run_from_pipeline_package(
        pipeline_file=str(package_path),
        arguments=arguments,
        run_name=run_name,
        experiment_name=experiment_name,
    )

    run_id = submitted_run.run_id

    if not run_id:
        raise RuntimeError("Kubeflow did not return a pipeline run ID.")

    logger.info("Kubeflow run submitted successfully: %s", run_id)

    completed_run = client.wait_for_run_completion(
        run_id=run_id,
        timeout=timeout_seconds,
    )

    run_status = getattr(
        getattr(completed_run, "run", None),
        "status",
        None,
    )

    logger.info(
        "Kubeflow run %s finished with status: %s",
        run_id,
        run_status,
    )

    if run_status and run_status.upper() not in {"SUCCEEDED"}:
        raise RuntimeError(
            f"Kubeflow pipeline run {run_id} finished with "
            f"status {run_status}."
        )

    logger.info("Customer segmentation pipeline completed.")


with DAG(
    dag_id="customer_segmentation_pipeline",
    description="Airflow orchestration for the Kubeflow customer segmentation pipeline",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "mlops-team",
        "depends_on_past": False,
        "retries": 0,
    },
    dagrun_timeout=timedelta(hours=7),
    tags=["mlops", "customer-segmentation", "airflow", "kubeflow"],
) as dag:

    submit_and_monitor_kubeflow = PythonOperator(
        task_id="submit_and_monitor_kubeflow_pipeline",
        python_callable=trigger_kubeflow_pipeline,
        execution_timeout=timedelta(hours=6),
    )
