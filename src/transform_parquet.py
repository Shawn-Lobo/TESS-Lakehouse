import io
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

try:
    from src.storage import find_latest_s3_key
except ImportError:
    from storage import find_latest_s3_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.transform")

SOLAR_TEFF_K = 5778.0


def compute_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich exoplanet catalog with stellar luminosity, habitable zone flags, and ESI."""
    out = df.copy()

    # Ensure core numeric columns exist and are safely coerced
    numeric_cols = ["pl_orbper", "pl_rade", "pl_eqt", "pl_insol", "st_teff", "st_rad", "sy_dist"]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    # 1. Stellar Luminosity (L / L_sun) via Stefan-Boltzmann Law: (R/R_sun)^2 * (T/T_sun)^4
    out["stellar_luminosity_solar"] = np.where(
        out["st_rad"].notna() & out["st_teff"].notna(),
        (out["st_rad"] ** 2) * ((out["st_teff"] / SOLAR_TEFF_K) ** 4),
        np.nan,
    )

    # 2. Conservative Habitable Zone Flag (Insolation Flux between 0.25 and 1.5 Earth fluxes)
    out["is_habitable_zone"] = out["pl_insol"].between(0.25, 1.50, inclusive="both")

    # 3. Rocky / Terrestrial Radius Flag (<= 1.6 Earth radii avoids mini-Neptune gas envelopes)
    out["is_rocky_candidate"] = out["pl_rade"].notna() & (out["pl_rade"] <= 1.60)

    # 4. High-Priority Earth-Like Discovery Flag (Habitable Zone + Rocky Size)
    out["is_earth_like_candidate"] = out["is_habitable_zone"] & out["is_rocky_candidate"]

    # 5. Simplified Earth Similarity Index (ESI) based on Radius (1.0 R_earth) & Flux (1.0 S_earth)
    radius_term = 1.0 - np.abs((out["pl_rade"] - 1.0) / (out["pl_rade"] + 1.0))
    flux_term = 1.0 - np.abs((out["pl_insol"] - 1.0) / (out["pl_insol"] + 1.0))
    out["earth_similarity_index"] = np.where(
        radius_term.notna() & flux_term.notna(),
        np.sqrt(np.clip(radius_term, 0, 1) * np.clip(flux_term, 0, 1)),
        np.nan,
    )

    # 6. Planet Size Classification
    conditions = [
        out["pl_rade"] <= 1.25,
        out["pl_rade"].between(1.25, 2.0, inclusive="right"),
        out["pl_rade"].between(2.0, 6.0, inclusive="right"),
        out["pl_rade"] > 6.0,
    ]
    labels = ["Earth-size", "Super-Earth", "Sub-Neptune", "Gas Giant"]
    out["planet_class"] = np.select(conditions, labels, default="Unknown")

    return out


def clean_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Standardize identifiers, deduplicate records, and apply physics enrichment."""
    df = df.dropna(how="all").copy()

    if "tic_id" in df.columns:
        tic_series = (
            df["tic_id"]
            .astype("string")
            .str.replace("TIC ", "", regex=False)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
        )
        df["tic_id"] = tic_series.where(
            tic_series.notna() & ~tic_series.str.lower().isin({"", "nan", "none", "<na>"}),
            pd.NA,
        )

    if dataset_name == "confirmed_planets" and "pl_name" in df.columns:
        df = df.drop_duplicates(subset=["pl_name"], keep="last")
    elif dataset_name == "tess_candidates" and "toi" in df.columns:
        df = df.drop_duplicates(subset=["toi"], keep="last")
        # Flag unconfirmed TESS Planet Candidates (PC) that are actively awaiting vetting
        if "tfopwg_disp" in df.columns:
            df["is_unconfirmed_pc"] = df["tfopwg_disp"].str.upper().str.strip() == "PC"

    return compute_physics_features(df)


def read_bronze_csv(dataset_name: str, snapshot_date: str, bronze_bucket: str) -> pd.DataFrame:
    """Load raw CSV from S3 Bronze if configured, otherwise read from local Bronze directory."""
    if bronze_bucket:
        s3_key = f"{dataset_name}/ingest_date={snapshot_date}/{dataset_name}.csv"
        logger.info("Reading Bronze CSV from s3://%s/%s", bronze_bucket, s3_key)
        s3_client = boto3.client("s3")
        try:
            obj = s3_client.get_object(Bucket=bronze_bucket, Key=s3_key)
            return pd.read_csv(io.BytesIO(obj["Body"].read()))
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code not in {"NoSuchKey", "404"}:
                raise
            # Fallback to latest available S3 partition if run on a different UTC day
            latest_key = find_latest_s3_key(
                s3_client,
                bucket=bronze_bucket,
                prefix=f"{dataset_name}/ingest_date=",
                suffix=f"/{dataset_name}.csv",
            )
            if not latest_key:
                raise FileNotFoundError(
                    f"No Bronze CSV found in s3://{bronze_bucket}/{dataset_name}/."
                ) from exc
            logger.info("Falling back to latest S3 Bronze CSV: s3://%s/%s", bronze_bucket, latest_key)
            obj = s3_client.get_object(Bucket=bronze_bucket, Key=latest_key)
            return pd.read_csv(io.BytesIO(obj["Body"].read()))

    local_path = Path("data/bronze") / dataset_name / f"ingest_date={snapshot_date}" / f"{dataset_name}.csv"
    if not local_path.exists():
        # Fallback to latest available local partition if run on a different UTC day
        matches = sorted(Path("data/bronze").glob(f"{dataset_name}/ingest_date=*/{dataset_name}.csv"))
        if not matches:
            raise FileNotFoundError(f"No Bronze CSV found for '{dataset_name}'. Run ingest_nasa.py first.")
        local_path = matches[-1]

    logger.info("Reading local Bronze CSV: %s", local_path)
    return pd.read_csv(local_path)


def write_silver_parquet(
    df: pd.DataFrame, dataset_name: str, snapshot_date: str, silver_bucket: str
) -> str:
    """Write cleaned DataFrame to Snappy-compressed Parquet in S3 Silver or local Silver."""
    buffer = io.BytesIO()
    df.to_parquet(buffer, engine="pyarrow", compression="snappy", index=False)
    parquet_bytes = buffer.getvalue()

    if silver_bucket:
        s3_key = f"{dataset_name}/ingest_date={snapshot_date}/{dataset_name}.parquet"
        s3_client = boto3.client("s3")
        s3_client.put_object(
            Bucket=silver_bucket,
            Key=s3_key,
            Body=parquet_bytes,
            ContentType="application/octet-stream",
        )
        uri = f"s3://{silver_bucket}/{s3_key}"
        logger.info("Wrote %d rows to S3 Silver: %s", len(df), uri)
        return uri

    out_dir = Path("data/silver") / dataset_name / f"ingest_date={snapshot_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset_name}.parquet"
    out_path.write_bytes(parquet_bytes)
    logger.info("Wrote %d rows to local Silver: %s", len(df), out_path)
    return str(out_path)


def run_transformation(
    bronze_bucket: Optional[str] = None,
    silver_bucket: Optional[str] = None,
) -> dict[str, str]:
    """Transform all Bronze CSV datasets into enriched Silver Parquet tables."""
    snapshot_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    b_bucket = (bronze_bucket or os.getenv("BRONZE_BUCKET_NAME", "")).strip()
    s_bucket = (silver_bucket or os.getenv("SILVER_BUCKET_NAME", "")).strip()

    outputs: dict[str, str] = {}
    for dataset_name in ["confirmed_planets", "tess_candidates"]:
        raw_df = read_bronze_csv(dataset_name, snapshot_date, b_bucket)
        clean_df = clean_dataset(raw_df, dataset_name)
        outputs[dataset_name] = write_silver_parquet(clean_df, dataset_name, snapshot_date, s_bucket)

    return outputs


def lambda_handler(event, context):
    """AWS Lambda entrypoint for Silver Parquet transformation."""
    logger.info("Transform Lambda triggered: %s", event)
    results = run_transformation()
    return {
        "statusCode": 200,
        "body": {
            "message": "Silver Parquet transformation complete",
            "files": results,
        },
    }


if __name__ == "__main__":
    run_transformation()
