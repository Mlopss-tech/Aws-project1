ankit@CLgiant:~/Supriya_project/Aws-project1/lambda$ cat lambda_function.py
 
import os
import json
import tarfile
import tempfile
import logging
from pathlib import Path
 
import boto3
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
 
 
£ ============================================================
£ 1. CONFIGURATION
£ ============================================================
 
REGION = "eu-north-1"
 
EXPECTED_MODEL_PACKAGE_ARN = (
    "arn:aws:sagemaker:eu-north-1:272694330758:"
    "model-package/telco-customer-churn-models/2"
)
 
EXPECTED_MODEL_PACKAGE_VERSION = 2
 
INPUT_BUCKET = "telco-mlops-yourname-2026"
INPUT_KEY = "batch-input/telco_batch_input.csv"
 
OUTPUT_BUCKET = "telco-mlops-yourname-2026"
OUTPUT_PREFIX = "batch-predictions"
 
ID_COLUMN = "customerID"
 
NUMERICAL_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]
 
CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]
 
FEATURE_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS
 
logger = logging.getLogger()
logger.setLevel(logging.INFO)
 
s3 = boto3.client("s3", region_name=REGION)
sagemaker = boto3.client("sagemaker", region_name=REGION)
 
 
£ ============================================================
£ 2. VALIDATE EVENT
£ ============================================================
 
def validate_event(event):
 
    detail = event.get("detail", {})
 
    package_arn = detail.get("ModelPackageArn")
    approval_status = detail.get("ModelApprovalStatus")
 
    if package_arn != EXPECTED_MODEL_PACKAGE_ARN:
        raise ValueError(
            f"Unexpected model package ARN: {package_arn}"
        )
 
    if approval_status != "Approved":
        raise ValueError(
            f"Model is not approved: {approval_status}"
        )
 
    return package_arn
 
 
£ ============================================================
£ 3. GET MODEL REGISTRY DETAILS
£ ============================================================
 
def get_model_metadata(package_arn):
 
    response = sagemaker.describe_model_package(
        ModelPackageName=package_arn
    )
 
    if response.get("ModelPackageStatus") != "Completed":
        raise ValueError("Model package is not Completed.")
 
    if response.get("ModelApprovalStatus") != "Approved":
        raise ValueError("Model package is not Approved.")
 
    if response.get("ModelPackageVersion") != EXPECTED_MODEL_PACKAGE_VERSION:
        raise ValueError("Unexpected model package version.")
 
    custom_metadata = response.get(
        "CustomerMetadataProperties", {}
    )
 
    model_artifact_uri = custom_metadata.get(
        "ModelArtifactS3Uri"
    )
 
    run_id = custom_metadata.get("RunId")
 
    if not model_artifact_uri:
        raise ValueError(
            "ModelArtifactS3Uri missing from model metadata."
        )
 
    if not run_id:
        raise ValueError("RunId missing from model metadata.")
 
    return {
        "model_artifact_uri": model_artifact_uri,
        "run_id": run_id
    }
 
 
£ ============================================================
£ 4. PARSE S3 URI
£ ============================================================
 
def parse_s3_uri(uri):
 
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}")
 
    bucket_and_key = uri.replace("s3://", "", 1)
 
    bucket, key = bucket_and_key.split("/", 1)
 
    return bucket, key
 
 
£ ============================================================
£ 5. DOWNLOAD MODEL ARCHIVE
£ ============================================================
 
def download_model_archive(model_artifact_uri, work_dir):
 
    bucket, key = parse_s3_uri(model_artifact_uri)
 
    archive_path = os.path.join(
        work_dir,
        "model.tar.gz"
    )
 
    logger.info("Downloading model artifact from %s", model_artifact_uri)
 
    s3.download_file(
        bucket,
        key,
        archive_path
    )
 
    return archive_path
 
 
£ ============================================================
£ 6. EXTRACT MODEL ARTIFACTS
£ ============================================================
 
def extract_model_artifacts(archive_path, work_dir):
 
    extract_dir = os.path.join(
        work_dir,
        "model"
    )
 
    os.makedirs(extract_dir, exist_ok=True)
 
    with tarfile.open(archive_path, "r:gz") as tar:
 
        £ Validate paths before extraction.
        root = Path(extract_dir).resolve()
 
        for member in tar.getmembers():
 
            destination = (root / member.name).resolve()
 
            if destination != root and root not in destination.parents:
                raise ValueError(
                    "Unsafe path found in model archive."
                )
 
        tar.extractall(
            path=extract_dir,
            filter="data"
        )
 
    required_files = [
        "model.json",
        "training_metadata.json",
        "preprocessor.joblib",
        "feature_columns.json"
    ]
 
    for filename in required_files:
 
        file_path = os.path.join(
            extract_dir,
            filename
        )
 
        if not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"Missing model artifact: {filename}"
            )
 
    return extract_dir
 
 
£ ============================================================
£ 7. LOAD MODEL AND PREPROCESSOR
£ ============================================================
 
def load_model_artifacts(model_dir):
 
    model_path = os.path.join(
        model_dir,
        "model.json"
    )
 
    preprocessor_path = os.path.join(
        model_dir,
        "preprocessor.joblib"
    )
 
    metadata_path = os.path.join(
        model_dir,
        "training_metadata.json"
    )
 
    feature_path = os.path.join(
        model_dir,
        "feature_columns.json"
    )
 
    £ Load XGBoost model.
    model = xgb.XGBClassifier()
 
    model.load_model(model_path)
 
    £ Load fitted preprocessing pipeline.
    preprocessor = joblib.load(
        preprocessor_path
    )
 
    with open(metadata_path, "r") as file:
        metadata = json.load(file)
 
    with open(feature_path, "r") as file:
        feature_columns = json.load(file)
 
    threshold = metadata.get(
        "prediction_threshold"
    )
 
    if not isinstance(threshold, (int, float)):
        raise ValueError("Invalid prediction threshold.")
 
    if not 0 <= threshold <= 1:
        raise ValueError("Prediction threshold must be between 0 and 1.")
 
    if not feature_columns:
        raise ValueError("Feature columns are missing.")
 
    if metadata.get("algorithm") != "XGBoost":
        raise ValueError("Unexpected model algorithm.")
 
    if metadata.get("xgboost_version") != xgb.__version__:
        raise ValueError(
            "XGBoost version mismatch. "
            f"Model requires {metadata.get('xgboost_version')}, "
            f"Lambda has {xgb.__version__}."
        )
 
    logger.info("Model loaded successfully.")
    logger.info("Run ID: %s", metadata.get("run_id"))
    logger.info("Prediction threshold: %s", threshold)
 
    return model, preprocessor, feature_columns, float(threshold)
 
 
£ ============================================================
£ 8. DOWNLOAD BATCH INPUT
£ ============================================================
 
def download_batch_input(work_dir):
 
    local_path = os.path.join(
        work_dir,
        "batch_input.csv"
    )
 
    logger.info(
        "Downloading batch input from s3://%s/%s",
        INPUT_BUCKET,
        INPUT_KEY
    )
 
    s3.download_file(
        INPUT_BUCKET,
        INPUT_KEY,
        local_path
    )
 
    return local_path
 
 
£ ============================================================
£ 9. CLEAN AND VALIDATE INPUT DATA
£ ============================================================
 
def clean_input_data(df):
 
    df.columns = df.columns.str.strip()
 
    if df.columns.duplicated().any():
        raise ValueError("Duplicate input column names found.")
 
    £ Remove target if it was accidentally included.
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])
 
    required_columns = (
        [ID_COLUMN] + FEATURE_COLUMNS
    )
 
    missing_columns = (
        set(required_columns) - set(df.columns)
    )
 
    if missing_columns:
        raise ValueError(
            f"Missing input columns: {sorted(missing_columns)}"
        )
 
    £ Ignore any additional non-feature columns.
    df = df[required_columns].copy()
 
    £ Validate customer IDs.
    df[ID_COLUMN] = (
        df[ID_COLUMN]
        .astype("string")
        .str.strip()
    )
 
    if df[ID_COLUMN].isna().any() or (df[ID_COLUMN] == "").any():
        raise ValueError("Missing customer IDs found.")
 
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")
 
    £ Clean numeric columns.
    for column in NUMERICAL_COLUMNS:
 
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )
 
        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        )
 
    £ Clean categorical columns.
    for column in CATEGORICAL_COLUMNS:
 
        df[column] = df[column].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )
 
        df[column] = df[column].replace(
            "",
            np.nan
        )
 
    return df
 
 
£ ============================================================
£ 10. GENERATE BATCH PREDICTIONS
£ ============================================================
 
def run_batch_inference(
    input_path,
    model,
    preprocessor,
    feature_columns,
    threshold
):
 
    logger.info("Reading batch input CSV.")
 
    df = pd.read_csv(input_path)
 
    df = clean_input_data(df)
 
    customer_ids = df[ID_COLUMN].copy()
 
    X = df[FEATURE_COLUMNS].copy()
 
    logger.info("Applying fitted preprocessing pipeline.")
 
    X_transformed = preprocessor.transform(X)
 
    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_columns
    )
 
    if X_transformed.shape[1] != len(feature_columns):
        raise ValueError("Transformed feature count mismatch.")
 
    if X_transformed.isnull().any().any():
        raise ValueError("Missing values remain after preprocessing.")
 
    logger.info("Generating churn probabilities.")
 
    probabilities = model.predict_proba(
        X_transformed
    )[:, 1]
 
    predictions = (
        probabilities >= threshold
    ).astype(int)
 
    results = pd.DataFrame({
        "customerID": customer_ids.to_numpy(),
        "churn_probability": probabilities,
        "predicted_churn": predictions,
        "predicted_churn_label": [
            "Yes" if value == 1 else "No"
            for value in predictions
        ]
    })
 
    logger.info(
        "Batch inference completed for %s customers.",
        len(results)
    )
 
    return results
 
 
£ ============================================================
£ 11. UPLOAD PREDICTIONS TO S3
£ ============================================================
 
def upload_predictions(results, run_id):
 
    event_id = os.environ.get(
        "AWS_REQUEST_ID",
        "batch"
    )
 
    output_key = (
        f"{OUTPUT_PREFIX}/{run_id}/"
        f"{event_id}/predictions.csv"
    )
 
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        delete=False
    ) as file:
 
        output_path = file.name
 
    try:
 
        results.to_csv(
            output_path,
            index=False
        )
 
        s3.upload_file(
            output_path,
            OUTPUT_BUCKET,
            output_key
        )
 
    finally:
 
        if os.path.exists(output_path):
            os.remove(output_path)
 
    output_uri = (
        f"s3://{OUTPUT_BUCKET}/{output_key}"
    )
 
    logger.info("Predictions uploaded to %s", output_uri)
 
    return output_uri
 
 
£ ============================================================
£ 12. LAMBDA HANDLER
£ ============================================================
 
def lambda_handler(event, context):
 
    logger.info(
        "Received EventBridge event: %s",
        json.dumps(event)
    )
 
    package_arn = validate_event(event)
 
    model_metadata = get_model_metadata(
        package_arn
    )
 
    run_id = model_metadata["run_id"]
 
    with tempfile.TemporaryDirectory() as work_dir:
 
        £ Download and extract registered model.
        archive_path = download_model_archive(
            model_metadata["model_artifact_uri"],
            work_dir
        )
 
        model_dir = extract_model_artifacts(
            archive_path,
            work_dir
        )
 
        £ Load model and fitted preprocessor.
        (
            model,
            preprocessor,
            feature_columns,
            threshold
        ) = load_model_artifacts(model_dir)
 
        £ Download batch input.
        input_path = download_batch_input(
            work_dir
        )
 
        £ Generate predictions.
        results = run_batch_inference(
            input_path,
            model,
            preprocessor,
            feature_columns,
            threshold
        )
 
        £ Upload predictions.
        output_uri = upload_predictions(
            results,
            run_id
        )
 
    return {
        "statusCode": 200,
        "body": json.dumps({
            "message": "Batch inference completed successfully.",
            "run_id": run_id,
            "model_package_arn": package_arn,
            "total_records": len(results),
            "prediction_threshold": threshold,
            "output_uri": output_uri
        })
    }