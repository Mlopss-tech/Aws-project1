
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

BUCKET_NAME = "telco-mlops-yourname-2026"

RAW_DATA_URI = (
    f"s3://{BUCKET_NAME}/raw/Telco-Customer-Churn.csv"
)

PROCESSED_S3_PREFIX = f"s3://{BUCKET_NAME}/processed"
MODEL_S3_PREFIX = f"s3://{BUCKET_NAME}/models"
EVALUATION_S3_PREFIX = f"s3://{BUCKET_NAME}/evaluation"


# ============================================================
# RUN ID GENERATION
# ============================================================

def generate_run_id():

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    return f"run-{timestamp}"


# ============================================================
# EXECUTE PIPELINE STAGE
# ============================================================

def execute_stage(stage_name, command):

    print("\n" + "=" * 70)
    print(f"STARTING STAGE: {stage_name}")
    print("=" * 70)

    print("Command:")
    print(" ".join(command))

    try:

        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=True
        )

        print("\n" + "=" * 70)
        print(f"STAGE COMPLETED: {stage_name}")
        print("=" * 70)

    except subprocess.CalledProcessError as error:

        print("\n" + "!" * 70)
        print(f"PIPELINE FAILED AT: {stage_name}")
        print(f"Exit code: {error.returncode}")
        print("Stopping pipeline. Remaining stages will not execute.")
        print("!" * 70)

        raise SystemExit(error.returncode)


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_pipeline(args):

    # Generate or reuse run ID
    run_id = args.run_id or generate_run_id()

    # Run-specific S3 path
    processed_prefix = f"{PROCESSED_S3_PREFIX}/{run_id}"

    print("\n")
    print("=" * 70)
    print("TELECOM CUSTOMER CHURN - MLOPS PIPELINE")
    print("=" * 70)

    print(f"Run ID: {run_id}")
    print(f"Bucket: {BUCKET_NAME}")
    print(f"Python: {sys.executable}")

    print(f"Processed S3 path: {processed_prefix}")

    # --------------------------------------------------------
    # STAGE 1: DATA PREPROCESSING
    # --------------------------------------------------------

    preprocessing_command = [

        sys.executable,
        "-m",
        "Training.preprocessing",

        "--input-s3-uri",
        RAW_DATA_URI,

        "--output-s3-prefix",
        PROCESSED_S3_PREFIX,

        "--local-dir",
        str(PROJECT_ROOT / args.local_dir / "preprocessing"),

        "--test-size",
        str(args.test_size),

        "--random-state",
        str(args.random_state),

        "--run-id",
        run_id
    ]

    execute_stage(
        "1 - DATA PREPROCESSING",
        preprocessing_command
    )

    # --------------------------------------------------------
    # STAGE 2: MODEL TRAINING
    # --------------------------------------------------------

    training_command = [

        sys.executable,
        "-m",
        "Training.train",

        # IMPORTANT: Pass run-specific processed prefix
        "--processed-s3-prefix",
        processed_prefix,

        "--model-s3-prefix",
        MODEL_S3_PREFIX,

        "--local-dir",
        str(PROJECT_ROOT / args.local_dir / "training"),

        "--run-id",
        run_id
    ]

    execute_stage(
        "2 - MODEL TRAINING",
        training_command
    )

    # --------------------------------------------------------
    # STAGE 3: MODEL EVALUATION
    # --------------------------------------------------------

    evaluation_command = [

        sys.executable,
        "-m",
        "Training.evaluate",

        # Same run-specific processed prefix
        "--processed-s3-prefix",
        processed_prefix,

        "--model-s3-prefix",
        MODEL_S3_PREFIX,

        "--evaluation-s3-prefix",
        EVALUATION_S3_PREFIX,

        "--local-dir",
        str(PROJECT_ROOT / args.local_dir / "evaluation"),

        "--run-id",
        run_id
    ]

    execute_stage(
        "3 - MODEL EVALUATION",
        evaluation_command
    )

    # --------------------------------------------------------
    # PIPELINE COMPLETED
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("MLOPS PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"Run ID: {run_id}")

    print("\nS3 ARTIFACT LOCATIONS:")

    print(f"Processed data: {processed_prefix}/")

    print(f"Model artifacts: {MODEL_S3_PREFIX}/{run_id}/")

    print(
        f"Evaluation report: "
        f"{EVALUATION_S3_PREFIX}/{run_id}/evaluation.json"
    )

    print("\nNext stage: SageMaker Model Registry integration.")

    print("=" * 70)


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Telecom Customer Churn MLOps Pipeline"
    )

    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional run ID. Generated automatically if omitted."
    )

    parser.add_argument(
        "--local-dir",
        type=str,
        default="artifacts",
        help="Local directory for pipeline artifacts."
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

    return parser.parse_args()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    arguments = parse_arguments()

    run_pipeline(arguments)
