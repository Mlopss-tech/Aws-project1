
import argparse
import logging
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def parse_s3_uri(s3_uri):
    parsed = urlparse(s3_uri)

    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")

    return parsed.netloc, parsed.path.lstrip("/")


def download_from_s3(s3_uri, local_path):
    bucket, key = parse_s3_uri(s3_uri)

    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    boto3.client("s3").download_file(
        bucket,
        key,
        str(local_path),
    )

    logger.info("Downloaded: %s", s3_uri)


def load_test_data(processed_s3_prefix, run_id, local_dir):
    local_dir = Path(local_dir)

    X_path = local_dir / "X_test.csv"
    y_path = local_dir / "y_test.csv"

    download_from_s3(
        f"{processed_s3_prefix.rstrip('/')}/X_test.csv",
        X_path,
    )

    download_from_s3(
        f"{processed_s3_prefix.rstrip('/')}/y_test.csv",
        y_path,
    )

    X_test = pd.read_csv(X_path)
    y_test = pd.read_csv(y_path)

    if y_test.shape[1] != 1:
        raise ValueError("y_test.csv must contain exactly one column.")

    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test row counts do not match.")

    if X_test.empty or y_test.empty:
        raise ValueError("Test data is empty.")

    y_test = y_test.iloc[:, 0].astype(int)

    if set(y_test.unique()) != {0, 1}:
        raise ValueError("Test data must contain both binary classes.")

    logger.info("Test samples loaded: %d", len(X_test))

    return X_test, y_test


def load_model(model_s3_prefix, run_id, local_dir):
    model_path = Path(local_dir) / "model.json"

    download_from_s3(
        f"{model_s3_prefix.rstrip('/')}/{run_id}/model.json",
        model_path,
    )

    model = xgb.XGBClassifier()
    model.load_model(str(model_path))

    logger.info("Model loaded successfully.")

    return model


def analyze_thresholds(model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]

    thresholds = [
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
    ]

    results = []

    for threshold in thresholds:

        y_pred = (probabilities >= threshold).astype(int)

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        roc_auc = roc_auc_score(y_test, probabilities)

        results.append({
            "threshold": threshold,
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
        })

    results_df = pd.DataFrame(results)

    print("\n========== THRESHOLD ANALYSIS ==========\n")
    print(results_df.to_string(index=False))

    return results_df


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--processed-s3-prefix",
        required=True,
    )

    parser.add_argument(
        "--model-s3-prefix",
        required=True,
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--local-dir",
        default="artifacts/threshold_analysis",
    )

    args = parser.parse_args()

    logger.info("Starting threshold analysis.")

    X_test, y_test = load_test_data(
        args.processed_s3_prefix,
        args.run_id,
        args.local_dir,
    )

    model = load_model(
        args.model_s3_prefix,
        args.run_id,
        args.local_dir,
    )

    results_df = analyze_thresholds(
        model,
        X_test,
        y_test,
    )

    output_path = Path(args.local_dir) / "threshold_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(output_path, index=False)

    logger.info("Results saved to: %s", output_path)


if __name__ == "__main__":
    main()
