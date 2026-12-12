import io
import logging
import os
from pathlib import Path
from typing import Optional

import boto3
import pandas as pd

logger = logging.getLogger("tess_lakehouse.storage")


def find_latest_s3_key(
    s3_client,
    bucket: str,
    prefix: str,
    suffix: str,
) -> Optional[str]:
    """Return the lexicographically latest S3 object key matching prefix and suffix."""
    paginator = s3_client.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key.endswith(suffix):
                keys.append(key)
    return max(keys) if keys else None


def read_latest_silver_parquet(
    dataset_name: str,
    silver_bucket: Optional[str] = None,
    local_silver_dir: Path = Path("data/silver"),
) -> pd.DataFrame:
    """Load the latest Silver Parquet snapshot from S3 (if configured) or local storage."""
    target_silver = (silver_bucket or os.getenv("SILVER_BUCKET_NAME", "")).strip()
    if target_silver:
        s3_client = boto3.client("s3")
        latest_key = find_latest_s3_key(
            s3_client,
            bucket=target_silver,
            prefix=f"{dataset_name}/ingest_date=",
            suffix=f"/{dataset_name}.parquet",
        )
        if not latest_key:
            raise FileNotFoundError(
                f"No Silver Parquet found in s3://{target_silver}/{dataset_name}/."
            )
        logger.info("Loading Silver Parquet from s3://%s/%s", target_silver, latest_key)
        obj = s3_client.get_object(Bucket=target_silver, Key=latest_key)
        return pd.read_parquet(io.BytesIO(obj["Body"].read()))

    matches = sorted(local_silver_dir.glob(f"{dataset_name}/ingest_date=*/{dataset_name}.parquet"))
    if not matches:
        raise FileNotFoundError(
            f"No Silver Parquet found for '{dataset_name}'. Run transform_parquet.py first."
        )
    logger.info("Loading local Silver Parquet: %s", matches[-1])
    return pd.read_parquet(matches[-1])
