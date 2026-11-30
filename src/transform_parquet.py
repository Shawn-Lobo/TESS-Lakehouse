import os
import io
import logging
from datetime import datetime, timezone
import pandas as pd
import boto3

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def transform_exoplanet_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans raw NASA telemetry and adds astrophysical classification flags."""
    initial_count = len(df)

    df = df.dropna(subset=["pl_name", "hostname", "disc_year"]).copy()
    df["disc_year"] = df["disc_year"].astype(int)

    df["discoverymethod"] = df["discoverymethod"].fillna("Unknown").str.strip()
    df["disc_facility"] = df["disc_facility"].fillna("Unknown").str.strip()

    df["is_habitable_candidate"] = (
        df["pl_rade"].between(0.5, 2.5) &
        df["pl_eqt"].between(180, 310)
    ).fillna(False)

    df["processed_at_utc"] = datetime.now(timezone.utc).isoformat()
    logger.info(
        "Cleaned %d -> %d records. Found %d habitable-zone candidates.",
        initial_count,
        len(df),
        df["is_habitable_candidate"].sum(),
    )
    return df


def run_etl(bronze_bucket: str | None = None, silver_bucket: str | None = None):
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    raw_key = f"exoplanets/ingest_date={run_date}/pscomppars_raw.csv"
    silver_key = f"exoplanets/ingest_date={run_date}/pscomppars_clean.parquet"

    if bronze_bucket and silver_bucket:
        s3 = boto3.client("s3")
        obj = s3.get_object(Bucket=bronze_bucket, Key=raw_key)
        df_raw = pd.read_csv(io.BytesIO(obj["Body"].read()))
        df_clean = transform_exoplanet_data(df_raw)

        parquet_buffer = io.BytesIO()
        df_clean.to_parquet(parquet_buffer, index=False, compression="snappy")
        s3.put_object(Bucket=silver_bucket, Key=silver_key, Body=parquet_buffer.getvalue())
        logger.info("Uploaded Parquet dataset to s3://%s/%s", silver_bucket, silver_key)
    else:
        local_bronze = os.path.join("data", "bronze", raw_key)
        local_silver = os.path.join("data", "silver", silver_key)
        os.makedirs(os.path.dirname(local_silver), exist_ok=True)

        df_raw = pd.read_csv(local_bronze)
        df_clean = transform_exoplanet_data(df_raw)
        df_clean.to_parquet(local_silver, index=False, compression="snappy")
        logger.info("Saved local Parquet dataset to %s", local_silver)


if __name__ == "__main__":
    run_etl(os.getenv("BRONZE_BUCKET_NAME"), os.getenv("SILVER_BUCKET_NAME"))
 