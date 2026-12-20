
import argparse
import json
import os
import tarfile

import boto3
from botocore.exceptions import ClientError


def download_s3_file(s3, bucket, key, destination):
    """Download a file from S3 to a local destination."""

    os.makedirs(os.path.dirname(destination), exist_ok=True)

    print(f"Downloading s3://{bucket}/{key}")
    

    s3.download_file(
        bucket,
        key,
        destination
    )


def ensure_model_package_group(sagemaker, package_group_name):
    """Create the SageMaker Model Package Group if it does not exist."""

    try:
        sagemaker.describe_model_package_group(
            ModelPackageGroupName=package_group_name
        )

        print(
            f"Model package group already exists: "
            f"{package_group_name}"
        )

    except ClientError as error:

        error_code = error.response["Error"]["Code"]

        if error_code not in (
            "ResourceNotFound",
            "ResourceNotFoundException",
            "ValidationException"
        ):
            raise

        print(
            f"Creating model package group: "
            f"{package_group_name}"
        )

        sagemaker.create_model_package_group(
            ModelPackageGroupName=package_group_name,
            ModelPackageGroupDescription=(
                "Telecom customer churn classification models"
            )
        )

        print("Model package group created successfully.")


def validate_evaluation(evaluation_file):
    """Validate the evaluation quality gate before registration."""

    with open(evaluation_file, "r") as file:
        evaluation = json.load(file)

    # Your evaluation.json structure uses:
    # evaluation["quality_gate"]["passed"]

    quality_gate = evaluation.get("quality_gate", {})

    if not quality_gate.get("passed", False):

        raise RuntimeError(
            "Model registration stopped: "
            "evaluation quality gate failed. "
            f"Status: {quality_gate.get('status', 'UNKNOWN')}"
        )

    print("\nEvaluation quality gate: PASSED")

    print("\nEvaluation metrics:")

    metrics = evaluation.get("metrics", {})

    for metric_name, metric_value in metrics.items():

        print(f"{metric_name}: {metric_value:.4f}")

    return evaluation


def create_model_archive(
    artifact_dir,
    artifact_files,
    archive_path
):
    """Package model and preprocessing artifacts into model.tar.gz."""

    print("\nCreating model archive...")

    with tarfile.open(archive_path, "w:gz") as archive:

        for filename in artifact_files:

            file_path = os.path.join(
                artifact_dir,
                filename
            )

            if not os.path.isfile(file_path):
                raise FileNotFoundError(
                    f"Required artifact not found: {file_path}"
                )

            archive.add(
                file_path,
                arcname=filename
            )

    print(f"Model archive created: {archive_path}")


def register_model(
    region,
    bucket,
    run_id,
    model_package_group,
    inference_image_uri,
    model_s3_prefix,
    processed_s3_prefix,
    evaluation_s3_prefix,
    registry_artifacts_s3_prefix,
    local_dir
):
    """Register the evaluated model in SageMaker Model Registry."""

    session = boto3.Session(
        region_name=region
    )

    s3 = session.client("s3")

    sagemaker = session.client("sagemaker")

    os.makedirs(
        local_dir,
        exist_ok=True
    )

    artifact_dir = os.path.join(
        local_dir,
        run_id
    )

    os.makedirs(
        artifact_dir,
        exist_ok=True
    )

    # --------------------------------------------------
    # 1. Download model artifacts from S3
    # --------------------------------------------------

    model_files = [
        "model.json",
        "training_metadata.json"
    ]

    print("\nDownloading model artifacts...")

    for filename in model_files:

        download_s3_file(
            s3=s3,
            bucket=bucket,
            key=(
                f"{model_s3_prefix.rstrip('/')}/"
                f"{run_id}/{filename}"
            ),
            destination=os.path.join(
                artifact_dir,
                filename
            )
        )

    # --------------------------------------------------
    # 2. Download preprocessing artifacts from S3
    # --------------------------------------------------

    preprocessing_files = [
        "preprocessor.joblib",
        "feature_columns.json"
    ]

    print("\nDownloading preprocessing artifacts...")

    for filename in preprocessing_files:

        download_s3_file(
            s3=s3,
            bucket=bucket,
            key=(
                f"{processed_s3_prefix.rstrip('/')}/"
                f"{run_id}/{filename}"
            ),
            destination=os.path.join(
                artifact_dir,
                filename
            )
        )

    # --------------------------------------------------
    # 3. Download evaluation results from S3
    # --------------------------------------------------

    evaluation_filename = "evaluation.json"

    evaluation_file = os.path.join(
        artifact_dir,
        evaluation_filename
    )

    print("\nDownloading evaluation results...")

    download_s3_file(
        s3=s3,
        bucket=bucket,
        key=(
            f"{evaluation_s3_prefix.rstrip('/')}/"
            f"{run_id}/{evaluation_filename}"
        ),
        destination=evaluation_file
    )

    # --------------------------------------------------
    # 4. Validate evaluation quality gate
    # --------------------------------------------------

    evaluation = validate_evaluation(
        evaluation_file
    )

    # Verify evaluation belongs to this run.

    if evaluation.get("run_id") != run_id:

        raise RuntimeError(
            "Evaluation run_id does not match "
            "the requested registration run."
        )

    # --------------------------------------------------
    # 5. Create model.tar.gz
    # --------------------------------------------------

    artifact_files = (
        model_files
        + preprocessing_files
        + [evaluation_filename]
    )

    archive_path = os.path.join(
        artifact_dir,
        "model.tar.gz"
    )

    create_model_archive(
        artifact_dir=artifact_dir,
        artifact_files=artifact_files,
        archive_path=archive_path
    )

    # --------------------------------------------------
    # 6. Upload model archive to S3
    # --------------------------------------------------

    archive_s3_key = (
        f"{registry_artifacts_s3_prefix.rstrip('/')}/"
        f"{run_id}/model.tar.gz"
    )

    print("\nUploading model archive to S3...")

    s3.upload_file(
        archive_path,
        bucket,
        archive_s3_key
    )

    model_artifact_uri = (
        f"s3://{bucket}/{archive_s3_key}"
    )

    print(
        f"Model archive uploaded: {model_artifact_uri}"
    )

    # --------------------------------------------------
    # 7. Ensure Model Package Group exists
    # --------------------------------------------------

    ensure_model_package_group(
        sagemaker=sagemaker,
        package_group_name=model_package_group
    )

    # --------------------------------------------------
    # 8. Register model in SageMaker Model Registry
    # --------------------------------------------------

    print("\nRegistering model in SageMaker Model Registry...")

    response = sagemaker.create_model_package(

        ModelPackageGroupName=model_package_group,

        ModelPackageDescription=(
            f"Telco customer churn XGBoost model "
            f"registered for run {run_id}"
        ),

        ModelApprovalStatus="PendingManualApproval",
    InferenceSpecification={
        "Containers": [
            {
                "Image": inference_image_uri,
                "ModelDataUrl": model_artifact_uri
            }
        ],
        "SupportedContentTypes": [
            "application/json"
        ],
        "SupportedResponseMIMETypes": [
            "application/json"
        ]
    },

        CustomerMetadataProperties={
            "RunId": run_id,
            "ECRImageUri": inference_image_uri,
            "ModelArtifactS3Uri": model_artifact_uri,
            "Algorithm": evaluation.get("algorithm", "XGBoost"),
            "PredictionThreshold": str(
                evaluation.get("prediction_threshold", "")
            )
        }
    )

    package_arn = response["ModelPackageArn"]

    # --------------------------------------------------
    # 9. Print registration details
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print("MODEL REGISTRATION SUCCESSFUL")

    print("=" * 60)

    print(f"Run ID: {run_id}")

    print(f"Model Package Group: {model_package_group}")

    print(f"Model Package ARN: {package_arn}")

    print(f"ECR Image URI: {inference_image_uri}")

    print(f"Model Artifact URI: {model_artifact_uri}")

    print("Approval Status: PendingManualApproval")

    print("=" * 60)

    return package_arn


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Register an evaluated XGBoost model "
            "in SageMaker Model Registry"
        )
    )

    parser.add_argument(
        "--region",
        required=True
    )

    parser.add_argument(
        "--bucket",
        required=True
    )

    parser.add_argument(
        "--run-id",
        required=True
    )

    parser.add_argument(
        "--model-package-group",
        default="telco-customer-churn-models"
    )

    parser.add_argument(
        "--inference-image-uri",
        required=True
    )

    parser.add_argument(
        "--model-s3-prefix",
        default="models"
    )

    parser.add_argument(
        "--processed-s3-prefix",
        default="processed"
    )

    parser.add_argument(
        "--evaluation-s3-prefix",
        default="evaluation"
    )

    parser.add_argument(
        "--registry-artifacts-s3-prefix",
        default="model-registry-artifacts"
    )

    parser.add_argument(
        "--local-dir",
        default="artifacts/registry"
    )

    args = parser.parse_args()

    register_model(
        region=args.region,
        bucket=args.bucket,
        run_id=args.run_id,
        model_package_group=args.model_package_group,
        inference_image_uri=args.inference_image_uri,
        model_s3_prefix=args.model_s3_prefix,
        processed_s3_prefix=args.processed_s3_prefix,
        evaluation_s3_prefix=args.evaluation_s3_prefix,
        registry_artifacts_s3_prefix=(
            args.registry_artifacts_s3_prefix
        ),
        local_dir=args.local_dir
    )


if __name__ == "__main__":
    main()
