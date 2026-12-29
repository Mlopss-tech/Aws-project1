 
import argparse
import subprocess
import sys
 
from datetime import datetime
from pathlib import Path
 
 
# ============================================================
# CONFIGURATION
# ============================================================
 
PROJECT_ROOT = Path(__file__).resolve().parent
 
BUCKET = "telco-mlops-yourname-2026"
 
MODEL_PACKAGE_GROUP = "telco-customer-churn-models"
 
# Existing Lambda inference image in ECR.
INFERENCE_IMAGE_URI = (
    "272694330758.dkr.ecr.eu-north-1.amazonaws.com/"
    "aws-mlops:lambda-v2"
)
 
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
 
    run_stage("STAGE 1: DATA PREPROCESSING", command)
 
 
# ============================================================
# STAGE 2: MODEL TRAINING
# ============================================================
 
def run_training(run_id):
 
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
 
    run_stage("STAGE 2: MODEL TRAINING", command)
 
 
# ============================================================
# STAGE 3: MODEL EVALUATION
# ============================================================
 
def run_evaluation(run_id):
 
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
 
    run_stage("STAGE 3: MODEL EVALUATION", command)
 
 
# ============================================================
# STAGE 4: MODEL REGISTRATION
# ============================================================
 
def register_model(run_id):
 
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
        INFERENCE_IMAGE_URI,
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
        "STAGE 4: SAGEMAKER MODEL REGISTRATION",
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
 
    run_id = datetime.now().strftime(
        "run-%Y%m%d-%H%M%S"
    )
 
    print("\n" + "#" * 65)
    print("TELECOM CUSTOMER CHURN - MLOPS CI PIPELINE")
    print("#" * 65)
 
    print(f"\nAWS REGION : {REGION}")
    print(f"RUN ID     : {run_id}")
    print(f"S3 BUCKET  : {BUCKET}")
    print(f"INFERENCE IMAGE: {INFERENCE_IMAGE_URI}")
 
    try:
 
        run_preprocessing(run_id)
 
        run_training(run_id)
 
        run_evaluation(run_id)
 
        register_model(run_id)
 
        print("\n" + "#" * 65)
        print("CI PIPELINE COMPLETED SUCCESSFULLY")
        print("#" * 65)
 
        print(f"\nRUN ID: {run_id}")
 
        print(
            "\nModel registration completed. "
            "Model is awaiting manual approval."
        )
 
    except Exception as error:
 
        print("\n" + "#" * 65)
        print("CI PIPELINE FAILED")
        print("#" * 65)
 
        print(f"\nError: {error}")
 
        sys.exit(1)
 
 
if __name__ == "__main__":
    main()
 
 
