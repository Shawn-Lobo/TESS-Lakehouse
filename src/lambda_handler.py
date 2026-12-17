import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

from src.ingest_nasa import run_ingestion
from src.transform_parquet import run_transformation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.lambda")


def lambda_handler(event: dict[str, Any] | None, context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint orchestrating weekly NASA TAP ingestion and Silver Parquet ETL."""
    bronze_bucket = os.getenv("BRONZE_BUCKET_NAME", "").strip()
    silver_bucket = os.getenv("SILVER_BUCKET_NAME", "").strip()

    if not bronze_bucket or not silver_bucket:
        raise ValueError(
            "Missing required S3 environment variables: "
            "BRONZE_BUCKET_NAME and SILVER_BUCKET_NAME must be set."
        )

    run_timestamp = datetime.now(UTC).isoformat()
    logger.info(
        "Starting TESS-Lakehouse weekly serverless ETL at %s (bronze=%s, silver=%s)",
        run_timestamp,
        bronze_bucket,
        silver_bucket,
    )

    ingested_files = run_ingestion(bronze_bucket=bronze_bucket)
    transformed_files = run_transformation(
        bronze_bucket=bronze_bucket,
        silver_bucket=silver_bucket,
    )

    payload = {
        "status": "success",
        "timestamp_utc": run_timestamp,
        "bronze_bucket": bronze_bucket,
        "silver_bucket": silver_bucket,
        "ingested_files": ingested_files,
        "transformed_files": transformed_files,
    }
    logger.info("Completed TESS-Lakehouse weekly serverless ETL successfully.")
    return {
        "statusCode": 200,
        "body": json.dumps(payload),
    }


if __name__ == "__main__":
    print(json.dumps(lambda_handler({}, None), indent=2))
