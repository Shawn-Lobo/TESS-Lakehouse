import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import boto3
import requests
from botocore.exceptions import ClientError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.ingest")

NASA_TAP_URL = "https://" + "exoplanetarchive.ipac.caltech.edu" + "/TAP/sync"


# 1. Confirmed Exoplanets (Baseline Catalog)
CONFIRMED_QUERY = """
SELECT
    pl_name,
    hostname,
    tic_id,
    discoverymethod,
    disc_year,
    pl_orbper,
    pl_orbsmax,
    pl_rade,
    pl_bmasse,
    pl_eqt,
    pl_insol,
    st_teff,
    st_rad,
    st_mass,
    sy_dist,
    ra,
    dec
FROM pscomppars
WHERE pl_name IS NOT NULL
""".strip()

# 2. TESS Objects of Interest (Unvetted Candidates for Discovery)
TOI_QUERY = """
SELECT
    toi,
    tid AS tic_id,
    tfopwg_disp,
    pl_orbper,
    pl_trandurh,
    pl_trandep,
    pl_rade,
    pl_insol,
    pl_eqt,
    st_teff,
    st_rad,
    st_dist AS sy_dist,
    ra,
    dec,
    rowupdate
FROM toi
WHERE toi IS NOT NULL
""".strip()

DATASETS: dict[str, str] = {
    "confirmed_planets": CONFIRMED_QUERY,
    "tess_candidates": TOI_QUERY,
}


def create_http_session() -> requests.Session:
    """Create a resilient HTTP session with exponential backoff retries."""
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def fetch_tap_table(session: requests.Session, dataset_name: str, query: str) -> str:
    """Execute an ADQL query against NASA's TAP API and return CSV text."""
    logger.info("Fetching '%s' from NASA Exoplanet Archive TAP API...", dataset_name)
    payload = {
        "query": " ".join(query.split()),
        "format": "csv",
    }

    response = session.post(NASA_TAP_URL, data=payload, timeout=60)
    if not response.ok:
        logger.error(
            "NASA TAP API error (%d) for '%s': %s",
            response.status_code,
            dataset_name,
            response.text[:500],
        )
    response.raise_for_status()

    csv_text = response.text
    lines = csv_text.splitlines()
    if len(lines) < 2:
        raise ValueError(f"NASA TAP API returned empty data for '{dataset_name}'.")

    logger.info("Retrieved %d rows for '%s'.", len(lines) - 1, dataset_name)
    return csv_text


def save_local(csv_data: str, dataset_name: str, snapshot_date: str) -> str:
    """Write raw CSV snapshot to local Bronze layer (zero-cost testing)."""
    output_dir = Path("data/bronze") / dataset_name / f"ingest_date={snapshot_date}"
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{dataset_name}.csv"

    file_path.write_text(csv_data, encoding="utf-8")
    logger.info("Saved local Bronze file: %s", file_path)
    return str(file_path)


def save_s3(csv_data: str, bucket: str, dataset_name: str, snapshot_date: str) -> str:
    """Upload raw CSV snapshot to AWS S3 Bronze layer with Hive partitioning."""
    s3_key = f"{dataset_name}/ingest_date={snapshot_date}/{dataset_name}.csv"
    s3_client = boto3.client("s3")

    try:
        s3_client.put_object(
            Bucket=bucket,
            Key=s3_key,
            Body=csv_data.encode("utf-8"),
            ContentType="text/csv",
            Metadata={
                "source": "nasa-exoplanet-archive",
                "dataset": dataset_name,
                "ingest_date": snapshot_date,
            },
        )
        uri = f"s3://{bucket}/{s3_key}"
        logger.info("Uploaded S3 Bronze file: %s", uri)
        return uri
    except ClientError as exc:
        logger.error("S3 upload failed for '%s': %s", dataset_name, exc)
        raise


def run_ingestion(bronze_bucket: Optional[str] = None) -> dict[str, str]:
    """Ingest all configured NASA tables into Bronze storage (S3 or local)."""
    snapshot_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    target_bucket = (bronze_bucket or os.getenv("BRONZE_BUCKET_NAME", "")).strip()
    session = create_http_session()
    outputs: dict[str, str] = {}

    for dataset_name, query in DATASETS.items():
        csv_data = fetch_tap_table(session, dataset_name, query)
        if target_bucket:
            outputs[dataset_name] = save_s3(csv_data, target_bucket, dataset_name, snapshot_date)
        else:
            outputs[dataset_name] = save_local(csv_data, dataset_name, snapshot_date)

    return outputs


def lambda_handler(event, context):
    """AWS Lambda entrypoint triggered weekly by Amazon EventBridge."""
    logger.info("EventBridge trigger received: %s", event)
    results = run_ingestion()
    return {
        "statusCode": 200,
        "body": {
            "message": "NASA TAP ingestion complete",
            "files": results,
        },
    }


if __name__ == "__main__":
    run_ingestion()
 