
import os
import json
import argparse
import boto3
import pandas as pd
import xgboost as xgb

from datetime import datetime, timezone
from urllib.parse import urlparse
from collections import Counter


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PARAMETERS = {
    "objective": "binary:logistic",
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.03,
    "min_child_weight": 3,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "gamma": 0.2,
    "reg_lambda": 3,
    "eval_metric": "logloss",
    "random_state": 42,
    "tree_method": "hist",
    "n_jobs": -1
}

# Used later by evaluation and inference.
PREDICTION_THRESHOLD = 0.35

# Historical tuning validation metrics.
# These are reference metrics, not the current run's evaluation.
TUNING_REFERENCE_METRICS = {
    "accuracy": 0.7941,
    "precision": 0.5903,
    "recall": 0.7324,
    "f1_score": 0.6537,
    "roc_auc": 0.8536,
    "best_cv_f1": 0.5713
}

TARGET_COLUMN = "Churn"


# ============================================================
# 2. S3 UTILITIES
# ============================================================

def parse_s3_uri(s3_uri):
    """Parse an S3 URI into bucket and key."""

    parsed = urlparse(s3_uri)

    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    if not key:
        raise ValueError(f"S3 URI must contain an object key or prefix: {s3_uri}")

    return bucket, key


def download_from_s3(s3_uri, local_path):
    """Download an S3 object to a local file."""

    bucket, key = parse_s3_uri(s3_uri)

    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)

    s3 = boto3.client("s3")

    print(f"Downloading s3://{bucket}/{key}")

    s3.download_file(
        bucket,
        key,
        local_path
    )

    print(f"Downloaded to: {local_path}")

    return local_path


def upload_to_s3(local_path, s3_uri):
    """Upload a local file to S3."""

    bucket, key = parse_s3_uri(s3_uri)

    s3 = boto3.client("s3")

    s3.upload_file(
        local_path,
        bucket,
        key
    )

    print(f"Uploaded to s3://{bucket}/{key}")


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

def load_training_data(processed_s3_prefix, local_dir):
    """
    Download X_train.csv and y_train.csv from the
    preprocessing run's S3 directory.
    """

    print("\n[STEP 1] Downloading training data...")

    os.makedirs(local_dir, exist_ok=True)

    prefix = processed_s3_prefix.rstrip("/")

    x_train_path = os.path.join(local_dir, "X_train.csv")
    y_train_path = os.path.join(local_dir, "y_train.csv")

    download_from_s3(
        f"{prefix}/X_train.csv",
        x_train_path
    )

    download_from_s3(
        f"{prefix}/y_train.csv",
        y_train_path
    )

    X_train = pd.read_csv(x_train_path)
    y_train_df = pd.read_csv(y_train_path)

    if TARGET_COLUMN not in y_train_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in y_train.csv"
        )

    y_train = y_train_df[TARGET_COLUMN]

    if X_train.empty or y_train.empty:
        raise ValueError("Training data is empty.")

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train have different numbers of records."
        )

    if X_train.columns.duplicated().any():
        raise ValueError("Duplicate feature columns found.")

    if X_train.isnull().any().any():
        raise ValueError("Missing values found in X_train.")

    if y_train.isnull().any():
        raise ValueError("Missing values found in y_train.")

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary values 0 and 1.")

    y_train = y_train.astype(int)

    print("Training data loaded successfully.")
    print("Training samples:", len(X_train))
    print("Number of features:", X_train.shape[1])
    print("Target distribution:", y_train.value_counts().to_dict())

    return X_train, y_train


# ============================================================
# 4. BUILD MODEL
# ============================================================

def build_model():
    """Initialize the XGBoost classifier."""

    print("\n[STEP 2] Building XGBoost model...")

    model = xgb.XGBClassifier(
        **MODEL_PARAMETERS
    )

    print("Model initialized.")
    print("Model parameters:", MODEL_PARAMETERS)

    return model


# ============================================================
# 5. TRAIN MODEL
# ============================================================

def train_model_instance(model, X_train, y_train):
    """Train the XGBoost classifier."""

    print("\n[STEP 3] Training model...")

    model.fit(
        X_train,
        y_train
    )

    print("Model training completed.")

    return model


# ============================================================
# 6. SAVE MODEL ARTIFACTS
# ============================================================

def save_model_artifacts(
    model,
    X_train,
    y_train,
    output_dir,
    run_id
):
    """
    Save model.json and training_metadata.json locally.
    """

    print("\n[STEP 4] Saving model artifacts...")

    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(
        output_dir,
        "model.json"
    )

    metadata_path = os.path.join(
        output_dir,
        "training_metadata.json"
    )

    # Save model in native XGBoost JSON format.
    model.save_model(model_path)

    # Capture training metadata.
    target_distribution = {
        str(label): int(count)
        for label, count in y_train.value_counts().items()
    }

    metadata = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "XGBoost",
        "model_type": "XGBClassifier",
        "parameters": MODEL_PARAMETERS,
        "prediction_threshold": PREDICTION_THRESHOLD,
        "tuning_reference_metrics": TUNING_REFERENCE_METRICS,
        "training_samples": int(len(X_train)),
        "feature_count": int(X_train.shape[1]),
        "feature_columns": X_train.columns.tolist(),
        "target_column": TARGET_COLUMN,
        "target_distribution": target_distribution,
        "xgboost_version": xgb.__version__
    }

    with open(metadata_path, "w") as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    print("Model saved:", model_path)
    print("Metadata saved:", metadata_path)

    return {
        "model_path": model_path,
        "metadata_path": metadata_path,
        "metadata": metadata
    }


# ============================================================
# 7. UPLOAD MODEL ARTIFACTS TO S3
# ============================================================

def upload_model_artifacts(
    model_path,
    metadata_path,
    model_s3_prefix,
    run_id
):
    """Upload model and metadata to the run-specific S3 folder."""

    print("\n[STEP 5] Uploading model artifacts to S3...")

    run_s3_prefix = (
        f"{model_s3_prefix.rstrip('/')}/{run_id}"
    )

    upload_to_s3(
        model_path,
        f"{run_s3_prefix}/model.json"
    )

    upload_to_s3(
        metadata_path,
        f"{run_s3_prefix}/training_metadata.json"
    )

    print("Model artifacts uploaded successfully.")

    return run_s3_prefix


# ============================================================
# 8. TRAINING PIPELINE
# ============================================================

def train_model_pipeline(
    processed_s3_prefix,
    model_s3_prefix,
    local_dir,
    run_id
):
    """Execute the complete model training workflow."""

    print("=" * 65)
    print("TELECOM CUSTOMER CHURN - MODEL TRAINING PIPELINE")
    print("=" * 65)

    # Local output directory for this run.
    run_local_dir = os.path.join(
        local_dir,
        "model",
        run_id
    )

    # Step 1: Load training data.
    X_train, y_train = load_training_data(
        processed_s3_prefix,
        os.path.join(run_local_dir, "input")
    )

    # Step 2: Build model.
    model = build_model()

    # Step 3: Train model.
    model = train_model_instance(
        model,
        X_train,
        y_train
    )

    # Step 4: Save model artifacts.
    artifacts = save_model_artifacts(
        model,
        X_train,
        y_train,
        run_local_dir,
        run_id
    )

    # Step 5: Upload artifacts to S3.
    run_s3_prefix = upload_model_artifacts(
        artifacts["model_path"],
        artifacts["metadata_path"],
        model_s3_prefix,
        run_id
    )

    print("\n" + "=" * 65)
    print("MODEL TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

    return {
        "run_id": run_id,
        "model_s3_prefix": run_s3_prefix,
        "model_path": artifacts["model_path"],
        "metadata_path": artifacts["metadata_path"],
        "prediction_threshold": PREDICTION_THRESHOLD,
        "training_samples": len(X_train),
        "feature_count": X_train.shape[1]
    }


# ============================================================
# 9. COMMAND LINE EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train Telecom Customer Churn XGBoost model"
    )

    parser.add_argument(
        "--processed-s3-prefix",
        required=True,
        help="S3 prefix containing preprocessing artifacts for this run"
    )

    parser.add_argument(
        "--model-s3-prefix",
        required=True,
        help="Base S3 prefix for model artifacts"
    )

    parser.add_argument(
        "--local-dir",
        default="artifacts",
        help="Local directory for downloaded and generated artifacts"
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Same run ID generated by preprocessing"
    )

    args = parser.parse_args()

    result = train_model_pipeline(
        processed_s3_prefix=args.processed_s3_prefix,
        model_s3_prefix=args.model_s3_prefix,
        local_dir=args.local_dir,
        run_id=args.run_id
    )

    print("\nTRAINING SUMMARY")
    print(json.dumps(result, indent=4))
