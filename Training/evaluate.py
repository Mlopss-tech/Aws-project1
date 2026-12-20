
import os
import json
import argparse
import boto3
import pandas as pd
import numpy as np
import xgboost as xgb

from datetime import datetime, timezone
from urllib.parse import urlparse

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

TARGET_COLUMN = "Churn"

# Keep these thresholds consistent with the agreed POC gate.
QUALITY_GATE_THRESHOLDS = {
    "accuracy": 0.75,
    "precision": 0.50,
    "recall": 0.70,
    "f1_score": 0.60,
    "roc_auc": 0.80
}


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
        raise ValueError(f"S3 URI must contain an object key: {s3_uri}")

    return bucket, key


def download_from_s3(s3_uri, local_path):
    """Download an S3 object to a local path."""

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
# 3. LOAD TEST DATA
# ============================================================

def load_test_data(processed_s3_prefix, local_dir):

    print("\n[STEP 1] Downloading test data...")

    os.makedirs(local_dir, exist_ok=True)

    prefix = processed_s3_prefix.rstrip("/")

    x_test_path = os.path.join(local_dir, "X_test.csv")
    y_test_path = os.path.join(local_dir, "y_test.csv")

    download_from_s3(
        f"{prefix}/X_test.csv",
        x_test_path
    )

    download_from_s3(
        f"{prefix}/y_test.csv",
        y_test_path
    )

    X_test = pd.read_csv(x_test_path)
    y_test_df = pd.read_csv(y_test_path)

    if TARGET_COLUMN not in y_test_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in y_test.csv"
        )

    y_test = y_test_df[TARGET_COLUMN]

    if X_test.empty or y_test.empty:
        raise ValueError("Test dataset is empty.")

    if len(X_test) != len(y_test):
        raise ValueError(
            "X_test and y_test have different numbers of records."
        )

    if X_test.columns.duplicated().any():
        raise ValueError("Duplicate feature columns found in X_test.")

    if X_test.isnull().any().any():
        raise ValueError("Missing values found in X_test.")

    if y_test.isnull().any():
        raise ValueError("Missing values found in y_test.")

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("Test target must contain only 0 and 1.")

    y_test = y_test.astype(int)

    if y_test.nunique() != 2:
        raise ValueError(
            "ROC-AUC evaluation requires both target classes in y_test."
        )

    print("Test data loaded successfully.")
    print("Test samples:", len(X_test))
    print("Number of features:", X_test.shape[1])
    print("Target distribution:", y_test.value_counts().to_dict())

    return X_test, y_test


# ============================================================
# 4. LOAD MODEL AND METADATA
# ============================================================

def load_model_artifacts(
    model_s3_prefix,
    local_dir,
    run_id
):

    print("\n[STEP 2] Downloading trained model artifacts...")

    os.makedirs(local_dir, exist_ok=True)

    run_prefix = (
        f"{model_s3_prefix.rstrip('/')}/{run_id}"
    )

    model_path = os.path.join(
        local_dir,
        "model.json"
    )

    metadata_path = os.path.join(
        local_dir,
        "training_metadata.json"
    )

    download_from_s3(
        f"{run_prefix}/model.json",
        model_path
    )

    download_from_s3(
        f"{run_prefix}/training_metadata.json",
        metadata_path
    )

    # Load XGBoost model.
    model = xgb.XGBClassifier()

    model.load_model(model_path)

    # Load training metadata.
    with open(metadata_path, "r") as file:
        metadata = json.load(file)

    if metadata.get("run_id") != run_id:
        raise ValueError(
            "Model metadata run_id does not match requested run_id."
        )

    if metadata.get("algorithm") != "XGBoost":
        raise ValueError(
            "Unexpected model algorithm in training metadata."
        )

    feature_columns = metadata.get("feature_columns")

    if not feature_columns:
        raise ValueError(
            "feature_columns missing from training metadata."
        )

    threshold = metadata.get("prediction_threshold")

    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError(
            "Invalid prediction_threshold in training metadata."
        )

    print("Model loaded successfully.")
    print("Model run ID:", metadata["run_id"])
    print("Prediction threshold:", threshold)
    print("Expected feature count:", len(feature_columns))

    return model, metadata, feature_columns, float(threshold)


# ============================================================
# 5. VALIDATE FEATURE COLUMNS
# ============================================================

def validate_features(X_test, feature_columns):

    print("\n[STEP 3] Validating feature columns...")

    expected_columns = set(feature_columns)
    actual_columns = set(X_test.columns)

    missing_columns = expected_columns - actual_columns
    unexpected_columns = actual_columns - expected_columns

    if missing_columns or unexpected_columns:
        raise ValueError(
            "Feature mismatch detected. "
            f"Missing columns: {sorted(missing_columns)}. "
            f"Unexpected columns: {sorted(unexpected_columns)}."
        )

    # Reorder columns to exactly match training order.
    X_test = X_test[feature_columns]

    print("Feature validation successful.")
    print("Feature order aligned with training data.")

    return X_test


# ============================================================
# 6. GENERATE PREDICTIONS
# ============================================================

def generate_predictions(
    model,
    X_test,
    threshold
):

    print("\n[STEP 4] Generating predictions...")

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    print("Predictions generated successfully.")
    print("Prediction threshold:", threshold)

    return predictions, probabilities


# ============================================================
# 7. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(
    y_test,
    predictions,
    probabilities
):

    print("\n[STEP 5] Calculating evaluation metrics...")

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities
            )
        )
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    confusion = {
        "true_negative": int(matrix[0][0]),
        "false_positive": int(matrix[0][1]),
        "false_negative": int(matrix[1][0]),
        "true_positive": int(matrix[1][1])
    }

    print("\nEvaluation metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion matrix:")
    print(confusion)

    return metrics, confusion


# ============================================================
# 8. APPLY MODEL QUALITY GATE
# ============================================================

def apply_quality_gate(metrics):

    print("\n[STEP 6] Applying model quality gate...")

    gate_results = {}

    for metric, minimum_value in QUALITY_GATE_THRESHOLDS.items():

        actual_value = metrics[metric]

        passed = actual_value >= minimum_value

        gate_results[metric] = {
            "actual": actual_value,
            "minimum_required": minimum_value,
            "passed": passed
        }

        status = "PASS" if passed else "FAIL"

        print(
            f"{metric}: {status} "
            f"(actual={actual_value:.4f}, "
            f"required={minimum_value:.4f})"
        )

    overall_passed = all(
        result["passed"]
        for result in gate_results.values()
    )

    print("\nOverall quality gate:", (
        "PASSED" if overall_passed else "FAILED"
    ))

    return overall_passed, gate_results


# ============================================================
# 9. SAVE EVALUATION REPORT
# ============================================================

def save_evaluation_report(
    output_dir,
    run_id,
    metadata,
    threshold,
    metrics,
    confusion,
    overall_passed,
    gate_results,
    test_samples
):

    print("\n[STEP 7] Saving evaluation report...")

    os.makedirs(output_dir, exist_ok=True)

    evaluation_report = {
        "run_id": run_id,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": metadata["algorithm"],
        "model_type": metadata["model_type"],
        "prediction_threshold": threshold,
        "test_samples": int(test_samples),
        "feature_count": metadata["feature_count"],
        "metrics": metrics,
        "confusion_matrix": confusion,
        "quality_gate": {
            "status": "PASSED" if overall_passed else "FAILED",
            "passed": overall_passed,
            "thresholds": gate_results
        },
        "tuning_reference_metrics": metadata.get(
            "tuning_reference_metrics"
        ),
        "evaluation_note": (
            "Metrics are calculated on the current run's test split. "
            "The historical tuning reference metrics are not used "
            "as current evaluation results. The test split has been "
            "previously inspected during exploratory threshold analysis."
        ),
        "xgboost_version": xgb.__version__
    }

    report_path = os.path.join(
        output_dir,
        "evaluation.json"
    )

    with open(report_path, "w") as file:
        json.dump(
            evaluation_report,
            file,
            indent=4
        )

    print("Evaluation report saved:", report_path)

    return report_path, evaluation_report


# ============================================================
# 10. UPLOAD EVALUATION REPORT TO S3
# ============================================================

def upload_evaluation_report(
    report_path,
    evaluation_s3_prefix,
    run_id
):

    print("\n[STEP 8] Uploading evaluation report to S3...")

    run_s3_prefix = (
        f"{evaluation_s3_prefix.rstrip('/')}/{run_id}"
    )

    report_s3_uri = (
        f"{run_s3_prefix}/evaluation.json"
    )

    upload_to_s3(
        report_path,
        report_s3_uri
    )

    return report_s3_uri


# ============================================================
# 11. EVALUATION PIPELINE
# ============================================================

def evaluate_model_pipeline(
    processed_s3_prefix,
    model_s3_prefix,
    evaluation_s3_prefix,
    local_dir,
    run_id
):

    print("=" * 65)
    print("TELECOM CUSTOMER CHURN - MODEL EVALUATION PIPELINE")
    print("=" * 65)

    run_local_dir = os.path.join(
        local_dir,
        "evaluation",
        run_id
    )

    # Step 1: Load test data.
    X_test, y_test = load_test_data(
        processed_s3_prefix,
        os.path.join(run_local_dir, "input")
    )

    # Step 2: Load model and metadata.
    model, metadata, feature_columns, threshold = (
        load_model_artifacts(
            model_s3_prefix,
            os.path.join(run_local_dir, "model"),
            run_id
        )
    )

    # Step 3: Validate and align features.
    X_test = validate_features(
        X_test,
        feature_columns
    )

    # Step 4: Generate predictions.
    predictions, probabilities = generate_predictions(
        model,
        X_test,
        threshold
    )

    # Step 5: Calculate metrics.
    metrics, confusion = calculate_metrics(
        y_test,
        predictions,
        probabilities
    )

    # Step 6: Apply quality gate.
    overall_passed, gate_results = apply_quality_gate(
        metrics
    )

    # Step 7: Save evaluation report.
    report_path, report = save_evaluation_report(
        output_dir=run_local_dir,
        run_id=run_id,
        metadata=metadata,
        threshold=threshold,
        metrics=metrics,
        confusion=confusion,
        overall_passed=overall_passed,
        gate_results=gate_results,
        test_samples=len(X_test)
    )

    # Step 8: Upload report even if quality gate fails.
    report_s3_uri = upload_evaluation_report(
        report_path,
        evaluation_s3_prefix,
        run_id
    )

    print("\n" + "=" * 65)
    print("MODEL EVALUATION COMPLETED")
    print("=" * 65)

    print("Evaluation report:", report_s3_uri)
    print("Quality gate:", report["quality_gate"]["status"])

    return {
        "run_id": run_id,
        "evaluation_s3_uri": report_s3_uri,
        "metrics": metrics,
        "quality_gate_passed": overall_passed
    }


# ============================================================
# 12. COMMAND LINE EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate Telecom Customer Churn XGBoost model"
    )

    parser.add_argument(
        "--processed-s3-prefix",
        required=True,
        help="S3 prefix containing test data"
    )

    parser.add_argument(
        "--model-s3-prefix",
        required=True,
        help="Base S3 prefix containing trained model artifacts"
    )

    parser.add_argument(
        "--evaluation-s3-prefix",
        required=True,
        help="Base S3 prefix for evaluation reports"
    )

    parser.add_argument(
        "--local-dir",
        default="artifacts",
        help="Local directory for downloaded and generated artifacts"
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Same run ID used during preprocessing and training"
    )

    args = parser.parse_args()

    result = evaluate_model_pipeline(
        processed_s3_prefix=args.processed_s3_prefix,
        model_s3_prefix=args.model_s3_prefix,
        evaluation_s3_prefix=args.evaluation_s3_prefix,
        local_dir=args.local_dir,
        run_id=args.run_id
    )

    print("\nEVALUATION SUMMARY")
    print(json.dumps(result, indent=4))

    if not result["quality_gate_passed"]:
        raise SystemExit(
            "Model failed quality gate. Model registration must be stopped."
        )
