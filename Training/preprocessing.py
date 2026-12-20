
import os
import json
import argparse
import joblib
import boto3
import numpy as np
import pandas as pd

from datetime import datetime, timezone
from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer


# ==================================================
# 1. CONFIGURATION
# ==================================================

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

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

REQUIRED_COLUMNS = (
    [ID_COLUMN] + FEATURE_COLUMNS + [TARGET_COLUMN]
)


# ==================================================
# 2. S3 UTILITIES
# ==================================================

def parse_s3_uri(s3_uri):

    parsed = urlparse(s3_uri)

    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"Invalid S3 URI: {s3_uri}")

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    return bucket, key


def download_from_s3(s3_uri, local_path):

    print("\n[STEP 1] Downloading raw dataset from S3...")

    bucket, key = parse_s3_uri(s3_uri)

    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)

    s3 = boto3.client("s3")

    s3.download_file(
        bucket,
        key,
        local_path
    )

    print(f"Downloaded: {s3_uri}")
    print(f"Local path: {local_path}")

    return local_path


def upload_to_s3(local_path, s3_uri):

    bucket, key = parse_s3_uri(s3_uri)

    s3 = boto3.client("s3")

    s3.upload_file(
        local_path,
        bucket,
        key
    )

    print(f"Uploaded: s3://{bucket}/{key}")


def upload_directory_to_s3(local_directory, s3_prefix):

    print("\n[STEP 7] Uploading processed artifacts to S3...")

    bucket, prefix = parse_s3_uri(s3_prefix)

    s3 = boto3.client("s3")

    for root, _, files in os.walk(local_directory):

        for filename in files:

            local_path = os.path.join(root, filename)

            relative_path = os.path.relpath(
                local_path,
                local_directory
            )

            s3_key = f"{prefix.rstrip('/')}/{relative_path.replace(os.sep, '/')}"

            s3.upload_file(
                local_path,
                bucket,
                s3_key
            )

            print(f"Uploaded: s3://{bucket}/{s3_key}")


# ==================================================
# 3. LOAD AND VALIDATE DATA
# ==================================================

def load_data(input_path):

    print("\n[STEP 2] Loading dataset...")

    df = pd.read_csv(input_path)

    df.columns = df.columns.str.strip()

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found.")

    missing_columns = (
        set(REQUIRED_COLUMNS) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    print("Dataset shape:", df.shape)

    return df


# ==================================================
# 4. DATA CLEANING
# ==================================================

def clean_data(df):

    print("\n[STEP 3] Cleaning dataset...")

    # Validate customer IDs
    df[ID_COLUMN] = df[ID_COLUMN].astype("string").str.strip()

    if df[ID_COLUMN].isna().any() or (df[ID_COLUMN] == "").any():
        raise ValueError("Missing customer IDs found.")

    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    # Convert numerical columns
    for column in NUMERICAL_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Clean categorical columns
    for column in CATEGORICAL_COLUMNS:

        df[column] = df[column].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

        df[column] = df[column].replace("", np.nan)

    # Validate and encode target
    df[TARGET_COLUMN] = (
        df[TARGET_COLUMN]
        .astype("string")
        .str.strip()
    )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values found.")

    target_mapping = {
        "No": 0,
        "Yes": 1
    }

    invalid_targets = (
        set(df[TARGET_COLUMN].unique())
        - set(target_mapping.keys())
    )

    if invalid_targets:
        raise ValueError(
            f"Invalid target values: {invalid_targets}"
        )

    df[TARGET_COLUMN] = (
        df[TARGET_COLUMN]
        .map(target_mapping)
        .astype(int)
    )

    # Do not remove customers merely because their
    # feature values are identical.
    print("Exact duplicate rows:", df.duplicated().sum())

    print("Missing values:")
    print(df.isnull().sum())

    return df


# ==================================================
# 5. TRAIN / TEST SPLIT
# ==================================================

def split_data(df, test_size=0.20, random_state=42):

    print("\n[STEP 4] Splitting dataset...")

    customer_ids = df[ID_COLUMN].copy()

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    train_idx, test_idx = train_test_split(
        df.index.to_numpy(),
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    X_train = X.loc[train_idx].copy()
    X_test = X.loc[test_idx].copy()

    y_train = y.loc[train_idx].copy()
    y_test = y.loc[test_idx].copy()

    id_train = customer_ids.loc[train_idx]
    id_test = customer_ids.loc[test_idx]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        id_train,
        id_test
    )


# ==================================================
# 6. BUILD PREPROCESSING PIPELINE
# ==================================================

def build_preprocessor():

    print("\n[STEP 5] Building preprocessing pipeline...")

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            NUMERICAL_COLUMNS
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_COLUMNS
        )
    ])

    return preprocessor


# ==================================================
# 7. FIT AND TRANSFORM
# ==================================================

def transform_data(preprocessor, X_train, X_test):

    print("\n[STEP 6] Transforming data...")

    # Fit only on training data
    X_train_array = preprocessor.fit_transform(X_train)

    # Reuse fitted transformations on test data
    X_test_array = preprocessor.transform(X_test)

    feature_names = (
        preprocessor.get_feature_names_out().tolist()
    )

    X_train_processed = pd.DataFrame(
        X_train_array,
        columns=feature_names,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_array,
        columns=feature_names,
        index=X_test.index
    )

    print("Training shape:", X_train_processed.shape)
    print("Testing shape:", X_test_processed.shape)

    return (
        X_train_processed,
        X_test_processed,
        feature_names
    )


# ==================================================
# 8. SAVE ARTIFACTS
# ==================================================

def save_artifacts(
    output_dir,
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test,
    id_train,
    id_test,
    feature_names,
    cleaned_df
):

    print("\n[STEP 7] Saving artifacts locally...")

    os.makedirs(output_dir, exist_ok=True)

    files = {
        "X_train.csv": X_train,
        "X_test.csv": X_test,
        "y_train.csv": y_train.rename(TARGET_COLUMN),
        "y_test.csv": y_test.rename(TARGET_COLUMN),
        "train_ids.csv": id_train.rename(ID_COLUMN),
        "test_ids.csv": id_test.rename(ID_COLUMN),
        "cleaned_data.csv": cleaned_df
    }

    for filename, data in files.items():

        data.to_csv(
            os.path.join(output_dir, filename),
            index=False
        )

    # Save fitted preprocessor
    joblib.dump(
        preprocessor,
        os.path.join(output_dir, "preprocessor.joblib")
    )

    # Save feature metadata
    with open(
        os.path.join(output_dir, "feature_columns.json"),
        "w"
    ) as file:

        json.dump(
            feature_names,
            file,
            indent=4
        )

    print("Artifacts saved successfully.")


# ==================================================
# 9. MAIN FUNCTION
# ==================================================

def preprocess_data(
    input_s3_uri,
    output_s3_prefix,
    local_dir="artifacts",
    test_size=0.20,
    random_state=42,
    run_id=None
):

    print("=" * 60)
    print("TELECOM CHURN PREPROCESSING PIPELINE")
    print("=" * 60)

    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime(
            "run-%Y%m%d-%H%M%S"
        )

    raw_local_path = os.path.join(
        local_dir,
        "raw",
        "Telco-Customer-Churn.csv"
    )

    processed_local_dir = os.path.join(
        local_dir,
        "processed",
        run_id
    )

    # 1. Download raw data from S3
    download_from_s3(
        input_s3_uri,
        raw_local_path
    )

    # 2. Load dataset
    df = load_data(raw_local_path)

    # 3. Clean dataset
    cleaned_df = clean_data(df)

    # 4. Split dataset
    (
        X_train,
        X_test,
        y_train,
        y_test,
        id_train,
        id_test
    ) = split_data(
        cleaned_df,
        test_size,
        random_state
    )

    # 5. Build preprocessing pipeline
    preprocessor = build_preprocessor()

    # 6. Transform data
    (
        X_train_processed,
        X_test_processed,
        feature_names
    ) = transform_data(
        preprocessor,
        X_train,
        X_test
    )

    # 7. Save artifacts locally
    save_artifacts(
        processed_local_dir,
        preprocessor,
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        id_train,
        id_test,
        feature_names,
        cleaned_df
    )

    # 8. Upload processed artifacts to S3
    run_s3_prefix = (
        f"{output_s3_prefix.rstrip('/')}/{run_id}"
    )

    upload_directory_to_s3(
        processed_local_dir,
        run_s3_prefix
    )

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")

    return {
        "run_id": run_id,
        "local_output_dir": processed_local_dir,
        "s3_output_prefix": run_s3_prefix,
        "train_samples": len(X_train_processed),
        "test_samples": len(X_test_processed),
        "feature_count": len(feature_names)
    }


# ==================================================
# 10. STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-s3-uri",
        required=True
    )

    parser.add_argument(
        "--output-s3-prefix",
        required=True
    )

    parser.add_argument(
        "--local-dir",
        default="artifacts"
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42
    )

    # Optional: reuse a specific run ID across preprocessing,
    # training, and evaluation. If omitted, a new run ID is generated.
    parser.add_argument(
        "--run-id",
        default=None
    )

    args = parser.parse_args()

    preprocess_data(
        input_s3_uri=args.input_s3_uri,
        output_s3_prefix=args.output_s3_prefix,
        local_dir=args.local_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        run_id=args.run_id
    )
