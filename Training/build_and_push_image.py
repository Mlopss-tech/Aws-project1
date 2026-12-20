
import argparse
import base64
import boto3
import subprocess
import sys


def run_command(command, input_text=None):
    print(f"\nRunning: {' '.join(command)}")

    result = subprocess.run(
        command,
        input=input_text,
        text=True,
        capture_output=True
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}"
        )

    return result.stdout


def build_and_push_image(region, repository, image_tag):
    session = boto3.Session(region_name=region)
    ecr = session.client("ecr")
    sts = session.client("sts")

    account_id = sts.get_caller_identity()["Account"]

    # Get the ECR repository URI
    response = ecr.describe_repositories(
        repositoryNames=[repository]
    )

    repository_uri = response["repositories"][0]["repositoryUri"]

    image_uri = f"{repository_uri}:{image_tag}"

    # Obtain temporary Docker authentication from ECR
    auth_response = ecr.get_authorization_token(
        registryIds=[account_id]
    )

    auth_data = auth_response["authorizationData"][0]

    decoded_token = base64.b64decode(
        auth_data["authorizationToken"]
    ).decode("utf-8")

    username, password = decoded_token.split(":", 1)

    registry_url = auth_data["proxyEndpoint"]

    # Docker login
    run_command(
        [
            "docker",
            "login",
            "--username",
            username,
            "--password-stdin",
            registry_url
        ],
        input_text=password
    )

    # Build image from the project root
    run_command([
        "docker",
        "build",
        "--platform",
        "linux/amd64",
        "-t",
        image_uri,
        "."
    ])

    # Push image to ECR
    run_command([
        "docker",
        "push",
        image_uri
    ])

    print(f"\nIMAGE_URI={image_uri}")

    return image_uri


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--region", required=True)
    parser.add_argument("--repository", default="aws-mlops")
    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    build_and_push_image(
        region=args.region,
        repository=args.repository,
        image_tag=args.run_id
    )


if __name__ == "__main__":
    main()
