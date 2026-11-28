
import argparse
import subprocess
import sys
import re

from datetime import datetime
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

BUCKET = "telco-mlops-yourname-2026"

ECR_REPOSITORY = "aws-mlops"

MODEL_PACKAGE_GROUP = "telco-customer-churn-models"

RAW_DATA_S3_URI = (
    f"s3://{BUCKET}/raw/Telco-Customer-Churn.csv"
)

PROCESSED_S3_PREFIX = f"s3://{BUCKET}/processed"

MODEL_S3_PREFIX = f"s3://{BUCKET}/models"

EVALUATION_S3_PREFIX = f"s3://{BUCKET}/evaluation"

REGISTRY_ARTIFACTS_S3_PREFIX = (
    f"s3://{BUCKET}/model-registry-artifacts"
)

LOCAL_DIR = "artifacts"

TEST_SIZE = "0.2"

RANDOM_STATE = "42"


# ============================================================
# HELPER FUNCTION
# ============================================================

def run_stage(stage_name, command):

    print("\n" + "=" * 65)
    print(f"STARTING: {stage_name}")
    print("=" * 65)

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT
    )

    if result.stdout:
        print(result.stdout)

    if result.returncode != 0:
        raise RuntimeError(
            f"{stage_name} failed with exit code "
            f"{result.returncode}"
        )

    print(f"\nSUCCESS: {stage_name}")

    return result.stdout


# ============================================================
# STAGE 1: PREPROCESSING
# ============================================================

def run_preprocessing(run_id):

    command = [
        sys.executable,
        "-m",
        "Training.preprocessing",

        "--input-s3-uri",
        RAW_DATA_S3_URI,

        "--output-s3-prefix",
        PROCESSED_S3_PREFIX,

        "--local-dir",
        LOCAL_DIR,

        "--test-size",
        TEST_SIZE,

        "--random-state",
        RANDOM_STATE,

        "--run-id",
        run_id
    ]

    run_stage(
        "STAGE 1: DATA PREPROCESSING",
        command
    )


# ============================================================
# STAGE 2: MODEL TRAINING
# ============================================================

def run_training(run_id):

    # IMPORTANT:
    # Preprocessing uploads files to processed/<RUN_ID>/
    # Therefore, training must receive this complete prefix.

    processed_run_prefix = (
        f"{PROCESSED_S3_PREFIX}/{run_id}"
    )

    command = [
        sys.executable,
        "-m",
        "Training.train",

        "--processed-s3-prefix",
        processed_run_prefix,

        "--model-s3-prefix",
        MODEL_S3_PREFIX,

        "--local-dir",
        LOCAL_DIR,

        "--run-id",
        run_id
    ]

    run_stage(
        "STAGE 2: MODEL TRAINING",
        command
    )


# ============================================================
# STAGE 3: MODEL EVALUATION
# ============================================================

def run_evaluation(run_id):

    # Use the same processed prefix as training.

    processed_run_prefix = (
        f"{PROCESSED_S3_PREFIX}/{run_id}"
    )

    command = [
        sys.executable,
        "-m",
        "Training.evaluate",

        "--processed-s3-prefix",
        processed_run_prefix,

        "--model-s3-prefix",
        MODEL_S3_PREFIX,

        "--evaluation-s3-prefix",
        EVALUATION_S3_PREFIX,

        "--local-dir",
        LOCAL_DIR,

        "--run-id",
        run_id
    ]

    run_stage(
        "STAGE 3: MODEL EVALUATION",
        command
    )


# ============================================================
# STAGE 4: BUILD AND PUSH DOCKER IMAGE
# ============================================================

def build_and_push_image(run_id):

    command = [
        sys.executable,
        "-m",
        "Training.build_and_push_image",

        "--region",
        REGION,

        "--repository",
        ECR_REPOSITORY,

        "--run-id",
        run_id
    ]

    output = run_stage(
        "STAGE 4: BUILDING AND PUSHING DOCKER IMAGE",
        command
    )

    match = re.search(
        r"IMAGE_URI=(\S+)",
        output
    )

    if not match:
        raise RuntimeError(
            "Could not extract IMAGE_URI from Docker build output."
        )

    image_uri = match.group(1)

    print(f"\nECR IMAGE URI: {image_uri}")

    return image_uri


# ============================================================
# STAGE 5: MODEL REGISTRATION
# ============================================================

def register_model(run_id, image_uri):

    command = [
        sys.executable,
        "-m",
        "Training.register",

        "--region",
        REGION,

        "--bucket",
        BUCKET,

        "--run-id",
        run_id,

        "--model-package-group",
        MODEL_PACKAGE_GROUP,

        "--inference-image-uri",
        image_uri,

        "--model-s3-prefix",
        "models",

        "--evaluation-s3-prefix",
        "evaluation",

        "--registry-artifacts-s3-prefix",
        "model-registry-artifacts",

        "--local-dir",
        "artifacts/registry"
    ]

    run_stage(
        "STAGE 5: SAGEMAKER MODEL REGISTRATION",
        command
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    global REGION

    parser = argparse.ArgumentParser(
        description="Telecom Customer Churn MLOps CI Pipeline"
    )

    parser.add_argument(
        "--region",
        default="eu-north-1",
        help="AWS region"
    )

    args = parser.parse_args()

    REGION = args.region

    # Generate one unique run ID for all stages.
    run_id = datetime.now().strftime(
        "run-%Y%m%d-%H%M%S"
    )

    print("\n" + "#" * 65)
    print("TELECOM CUSTOMER CHURN - MLOPS CI PIPELINE")
    print("#" * 65)

    print(f"\nAWS REGION : {REGION}")
    print(f"RUN ID     : {run_id}")
    print(f"S3 BUCKET  : {BUCKET}")

    try:

        # Stage 1
        run_preprocessing(run_id)

        # Stage 2
        run_training(run_id)

        # Stage 3
        run_evaluation(run_id)

        # Stage 4
        image_uri = build_and_push_image(run_id)

        # Stage 5
        register_model(
            run_id,
            image_uri
        )

        print("\n" + "#" * 65)
        print("CI PIPELINE COMPLETED SUCCESSFULLY")
        print("#" * 65)

        print(f"\nRUN ID: {run_id}")
        print(f"ECR IMAGE: {image_uri}")

        print(
            "\nModel registration completed with "
            "PendingManualApproval status."
        )

    except Exception as error:

        print("\n" + "#" * 65)
        print("CI PIPELINE FAILED")
        print("#" * 65)

        print(f"\nError: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()
