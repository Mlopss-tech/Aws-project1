
import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
)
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

    logger.info("Downloaded %s", s3_uri)


def upload_to_s3(local_path, s3_uri):
    bucket, key = parse_s3_uri(s3_uri)

    boto3.client("s3").upload_file(
        str(local_path),
        bucket,
        key,
    )

    logger.info("Uploaded %s", s3_uri)


def load_training_data(processed_s3_prefix, local_dir):
    local_dir = Path(local_dir)

    X_path = local_dir / "X_train.csv"
    y_path = local_dir / "y_train.csv"

    download_from_s3(
        f"{processed_s3_prefix.rstrip('/')}/X_train.csv",
        X_path,
    )

    download_from_s3(
        f"{processed_s3_prefix.rstrip('/')}/y_train.csv",
        y_path,
    )

    X = pd.read_csv(X_path)
    y = pd.read_csv(y_path)

    if y.shape[1] != 1:
        raise ValueError("y_train.csv must contain exactly one column.")

    if len(X) != len(y) or X.empty:
        raise ValueError("Invalid training data dimensions.")

    if X.isnull().any().any() or y.isnull().any().any():
        raise ValueError("Training data contains missing values.")

    y = y.iloc[:, 0].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain binary classes 0 and 1.")

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All model features must be numeric.")

    logger.info("Training samples: %d", len(X))
    logger.info("Features: %d", X.shape[1])

    return X, y


def tune_model(X_train, y_train):
    logger.info("Starting hyperparameter tuning.")

    base_model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=1,
    )

    parameter_space = {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "min_child_weight": [1, 3, 5],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.8, 0.9, 1.0],
        "gamma": [0, 0.1, 0.2],
        "reg_lambda": [1, 3, 5],
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=parameter_space,
        n_iter=15,
        scoring="f1",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    search.fit(X_train, y_train)

    logger.info("Best cross-validation F1: %.4f", search.best_score_)
    logger.info("Best parameters: %s", search.best_params_)

    return search.best_estimator_, search.best_params_, search.best_score_


def evaluate_validation_thresholds(model, X_val, y_val):
    logger.info("Evaluating thresholds on validation data.")

    probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = [round(x * 0.025, 3) for x in range(8, 29)]

    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )

        recall = recall_score(
            y_val, predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        accuracy = accuracy_score(y_val, predictions)

        results.append({
            "threshold": threshold,
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
        })

    results_df = pd.DataFrame(results)

    # Select maximum F1. If tied, prefer a closer
    # balance between precision and recall.
    best_row = max(
        results,
        key=lambda row: (
            row["f1_score"],
            -abs(row["precision"] - row["recall"]),
        ),
    )

    roc_auc = roc_auc_score(y_val, probabilities)

    results_df["roc_auc"] = round(roc_auc, 4)

    logger.info("Validation ROC-AUC: %.4f", roc_auc)

    print("\n========== VALIDATION THRESHOLD RESULTS ==========\n")
    print(results_df.to_string(index=False))

    print("\n========== SELECTED CANDIDATE ==========")
    print(f"Threshold : {best_row['threshold']}")
    print(f"Accuracy  : {best_row['accuracy']}")
    print(f"Precision : {best_row['precision']}")
    print(f"Recall    : {best_row['recall']}")
    print(f"F1-score  : {best_row['f1_score']}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

    return results_df, best_row, roc_auc


def save_candidate(
    model,
    best_params,
    cv_f1,
    threshold,
    validation_metrics,
    results_df,
    model_s3_prefix,
    run_id,
    local_dir,
):
    local_dir = Path(local_dir)
    candidate_dir = local_dir / "candidate"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    model_path = candidate_dir / "model_candidate.json"
    model.save_model(str(model_path))

    results_path = candidate_dir / "validation_threshold_results.csv"
    results_df.to_csv(results_path, index=False)

    metadata = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_type": "XGBClassifier",
        "best_parameters": best_params,
        "best_cv_f1": float(cv_f1),
        "selected_threshold": float(threshold),
        "validation_metrics": validation_metrics,
        "model_artifact": "model_candidate.json",
    }

    metadata_path = candidate_dir / "tuning_metadata.json"

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    candidate_s3_prefix = (
        f"{model_s3_prefix.rstrip('/')}/{run_id}/candidate"
    )

    upload_to_s3(
        model_path,
        f"{candidate_s3_prefix}/model_candidate.json",
    )

    upload_to_s3(
        metadata_path,
        f"{candidate_s3_prefix}/tuning_metadata.json",
    )

    upload_to_s3(
        results_path,
        f"{candidate_s3_prefix}/validation_threshold_results.csv",
    )

    logger.info("Candidate artifacts saved successfully.")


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
        default="artifacts/tuning",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("TELECOM CHURN - MODEL TUNING")
    logger.info("=" * 60)

    X, y = load_training_data(
        args.processed_s3_prefix,
        args.local_dir,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    logger.info("Training subset: %d", len(X_train))
    logger.info("Validation subset: %d", len(X_val))

    model, best_params, cv_f1 = tune_model(
        X_train,
        y_train,
    )

    results_df, best_row, roc_auc = evaluate_validation_thresholds(
        model,
        X_val,
        y_val,
    )

    validation_metrics = {
        "accuracy": best_row["accuracy"],
        "precision": best_row["precision"],
        "recall": best_row["recall"],
        "f1_score": best_row["f1_score"],
        "roc_auc": round(roc_auc, 4),
    }

    save_candidate(
        model=model,
        best_params=best_params,
        cv_f1=cv_f1,
        threshold=best_row["threshold"],
        validation_metrics=validation_metrics,
        results_df=results_df,
        model_s3_prefix=args.model_s3_prefix,
        run_id=args.run_id,
        local_dir=args.local_dir,
    )

    logger.info("=" * 60)
    logger.info("MODEL TUNING COMPLETED")
    logger.info("Candidate threshold: %.3f", best_row["threshold"])
    logger.info("Candidate F1-score: %.4f", best_row["f1_score"])
    logger.info("Candidate saved separately; original model unchanged.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
