"""Launch an Amazon SageMaker Training Job reading S3 Gold and logging to SageMaker Managed MLflow.

Packages `src/anti_spoofing/` + `requirements.txt` into `sourcedir.tar.gz`, uploads it to S3,
and starts an AWS SageMaker Training Job (`ml.m5.xlarge`) using the official AWS Python 3.10
CPU container — zero local Docker required.
"""

from __future__ import annotations

import argparse
import io
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3

# Official AWS Deep Learning Container (CPU, Python 3.10, SageMaker Training Toolkit) in ap-southeast-1
SAGEMAKER_CPU_IMAGE_BY_REGION = {
    "ap-southeast-1": "763104351884.dkr.ecr.ap-southeast-1.amazonaws.com/pytorch-training:2.2.0-cpu-py310-ubuntu20.04-sagemaker",
    "us-east-1": "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.2.0-cpu-py310-ubuntu20.04-sagemaker",
}

SAGEMAKER_REQUIREMENTS = """lightgbm>=4.3.0
mlflow>=2.14.0
sagemaker-mlflow>=0.1.0
pyarrow>=14.0.0
scikit-learn==1.5.0
pydantic>=2.5.0
joblib>=1.3.0
"""

SAGEMAKER_ENTRYPOINT = """import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from anti_spoofing.train import main

if __name__ == "__main__":
    main()
"""


def build_and_upload_source_tarball(project_root: Path, bucket: str, s3_key: str) -> str:
    """Create sourcedir.tar.gz with src/anti_spoofing/, entry script, and requirements.txt."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        src_dir = project_root / "src" / "anti_spoofing"
        for py_file in src_dir.glob("*.py"):
            tar.add(py_file, arcname=f"src/anti_spoofing/{py_file.name}")

        for name, content in [
            ("requirements.txt", SAGEMAKER_REQUIREMENTS),
            ("run_train.py", SAGEMAKER_ENTRYPOINT),
        ]:
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    buf.seek(0)
    s3 = boto3.client("s3")
    s3.upload_fileobj(buf, bucket, s3_key)
    s3_uri = f"s3://{bucket}/{s3_key}"
    print(f"Uploaded SageMaker source bundle -> {s3_uri}")
    return s3_uri


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit Anti-Spoofing Training Job to Amazon SageMaker.")
    parser.add_argument("--bucket", required=True, help="S3 Lakehouse bucket name")
    parser.add_argument("--role-arn", required=True, help="SageMaker Execution IAM Role ARN")
    parser.add_argument("--mlflow-arn", required=True, help="SageMaker Managed MLflow Tracking Server ARN")
    parser.add_argument("--region", default="ap-southeast-1")
    parser.add_argument("--instance-type", default="ml.m5.xlarge")
    parser.add_argument("--target-fpr", default="0.01")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    job_name = f"anti-spoofing-train-{timestamp_tag}"

    source_s3_uri = build_and_upload_source_tarball(
        project_root=project_root,
        bucket=args.bucket,
        s3_key=f"sagemaker-code/{job_name}/sourcedir.tar.gz",
    )

    image_uri = SAGEMAKER_CPU_IMAGE_BY_REGION[args.region]
    sm = boto3.client("sagemaker", region_name=args.region)

    sm.create_training_job(
        TrainingJobName=job_name,
        RoleArn=args.role_arn,
        AlgorithmSpecification={
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
        },
        HyperParameters={
            "sagemaker_program": "run_train.py",
            "sagemaker_submit_directory": source_s3_uri,
            "s3-bucket": args.bucket,
            "target-fpr": str(args.target_fpr),
            "mlflow-tracking-uri": args.mlflow_arn,
        },
        Environment={
            "MLFLOW_TRACKING_URI": args.mlflow_arn,
            "S3_BUCKET": args.bucket,
            "TARGET_FPR": str(args.target_fpr),
        },
        InputDataConfig=[
            {
                "ChannelName": "gold",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"s3://{args.bucket}/gold/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        OutputDataConfig={
            "S3OutputPath": f"s3://{args.bucket}/sagemaker-output/",
        },
        ResourceConfig={
            "InstanceType": args.instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": 20,
        },
        StoppingCondition={"MaxRuntimeInSeconds": 1800},
    )

    print(f"Submitted Amazon SageMaker Training Job: {job_name}")
    print("Waiting for completion (takes ~4-6 minutes including container startup)...")

    while True:
        resp = sm.describe_training_job(TrainingJobName=job_name)
        status = resp["TrainingJobStatus"]
        secondary = resp.get("SecondaryStatus", "")
        print(f"  Status: {status} ({secondary})")
        if status in {"Completed", "Failed", "Stopped"}:
            if status == "Failed":
                raise RuntimeError(f"SageMaker Training Job failed: {resp.get('FailureReason')}")
            print(f"\nTraining Job {status}!")
            print(f"Model artifact -> {resp['ModelArtifacts']['S3ModelArtifacts']}")
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
