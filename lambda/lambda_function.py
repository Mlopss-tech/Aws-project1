
import os
import json
import uuid
import tarfile
import tempfile
import logging
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd
import joblib
import xgboost as xgb

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
sagemaker = boto3.client("sagemaker", region_name="eu-north-1")

BUCKET_NAME = os.environ.get(
    "BUCKET_NAME",
    "telco-mlops-yourname-2026"
)

INPUT_KEY = os.environ.get(
    "INPUT_KEY",
    "batch-input/telco_batch_input.csv"
)

OUTPUT_PREFIX = os.environ.get(
    "OUTPUT_PREFIX",
    "batch-output"
)

MODEL_GROUP = "telco-customer-churn-models"


def parse_s3_uri(uri):
    parsed = urlparse(uri)

    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")

    return parsed.netloc, parsed.path.lstrip("/")


def download_model(model_package_arn, work_dir):
    """
    Get the approved model package's S3 artifact
    and extract its model files.
    """

    response = sagemaker.describe_model_package(
        ModelPackageArn=model_package_arn
    )

    approval_status = response.get("ModelApprovalStatus")

    if approval_status != "Approved":
        raise ValueError(
            f"Model is not approved: {approval_status}"
        )

    containers = (
        response.get("InferenceSpecification", {})
        .get("Containers", [])
    )

    if not containers:
        raise ValueError(
            "No inference containers found in model package."
        )

    model_data_url = containers[0].get("ModelDataUrl")

    if not model_data_url:
        raise ValueError(
            "ModelDataUrl is missing from model package."
        )

    bucket, key = parse_s3_uri(model_data_url)

    archive_path = os.path.join(
        work_dir,
        "model.tar.gz"
    )

    logger.info("Downloading approved model artifact: %s", model_data_url)

    s3.download_file(bucket, key, archive_path)

    model_dir = os.path.join(work_dir, "model")
    os.makedirs(model_dir, exist_ok=True)

    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(
            path=model_dir,
            filter="data"
        )

    return model_dir, response


def run_batch_inference(model_dir, input_df):
    """
    Load the saved preprocessing object and XGBoost model.
    Return churn probabilities without applying a threshold.
    """

    model_path = os.path.join(model_dir, "model.json")
    preprocessor_path = os.path.join(
        model_dir,
        "preprocessor.joblib"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(preprocessor_path)

    # Preserve customer ID for the output, if provided.
    customer_ids = (
        input_df["customerID"].copy()
        if "customerID" in input_df.columns
        else pd.Series(
            range(1, len(input_df) + 1),
            name="customerID"
        )
    )

    # Remove ID and target columns from model input.
    features = input_df.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    ).copy()

    # Use the original training feature order when available.
    preprocessor = joblib.load(preprocessor_path)

    expected_columns = getattr(
        preprocessor,
        "feature_names_in_",
        None
    )

    if expected_columns is not None:
        expected_columns = list(expected_columns)

        missing = [
            col for col in expected_columns
            if col not in features.columns
        ]

        if missing:
            raise ValueError(
                f"Input CSV is missing required columns: {missing}"
            )

        features = features[expected_columns]

    logger.info("Preprocessing %s input rows", len(features))

    transformed = preprocessor.transform(features)

    # Load XGBoost model.
    booster = xgb.Booster()
    booster.load_model(model_path)

    matrix = xgb.DMatrix(transformed)

    probabilities = booster.predict(matrix)

    if len(probabilities) != len(input_df):
        raise ValueError(
            "Prediction count does not match input row count."
        )

    results = pd.DataFrame({
        "customerID": customer_ids,
        "churn_probability": probabilities
    })

    return results


def lambda_handler(event, context):

    logger.info(
        "Received EventBridge event: %s",
        json.dumps(event)
    )

    detail = event.get("detail", {})

    # Ignore events that are not approval events.
    if detail.get("ModelApprovalStatus") != "Approved":
        logger.info("Event is not an Approved model event. Skipping.")
        return {
            "status": "skipped",
            "reason": "ModelApprovalStatus is not Approved"
        }

    model_package_arn = detail.get("ModelPackageArn")

    if not model_package_arn:
        raise ValueError(
            "ModelPackageArn missing from EventBridge event."
        )

    # Verify model belongs to our intended package group.
    if MODEL_GROUP not in model_package_arn:
        raise ValueError(
            "Model package does not belong to the expected group."
        )

    request_id = (
        getattr(context, "aws_request_id", None)
        or str(uuid.uuid4())
    )

    with tempfile.TemporaryDirectory(
        dir="/tmp"
    ) as work_dir:

        # 1. Download the approved model artifact.
        model_dir, package_details = download_model(
            model_package_arn,
            work_dir
        )

        # 2. Download input CSV from S3.
        input_path = os.path.join(
            work_dir,
            "input.csv"
        )

        logger.info(
            "Downloading input CSV from s3://%s/%s",
            BUCKET_NAME,
            INPUT_KEY
        )

        s3.download_file(
            BUCKET_NAME,
            INPUT_KEY,
            input_path
        )

        input_df = pd.read_csv(input_path)

        if input_df.empty:
            raise ValueError("Input CSV contains no rows.")

        # 3. Perform batch inference.
        predictions = run_batch_inference(
            model_dir,
            input_df
        )

        # 4. Save prediction results.
        output_path = os.path.join(
            work_dir,
            "predictions.csv"
        )

        predictions.to_csv(
            output_path,
            index=False
        )

        package_version = package_details.get(
            "ModelPackageVersion",
            "unknown"
        )

        output_key = (
            f"{OUTPUT_PREFIX}/"
            f"model-version-{package_version}/"
            f"predictions-{request_id}.csv"
        )

        s3.upload_file(
            output_path,
            BUCKET_NAME,
            output_key
        )

    logger.info(
        "Batch inference completed. Output: s3://%s/%s",
        BUCKET_NAME,
        output_key
    )

    return {
        "status": "success",
        "model_package_arn": model_package_arn,
        "input_rows": len(input_df),
        "predictions": len(predictions),
        "output_location": f"s3://{BUCKET_NAME}/{output_key}"
    }

