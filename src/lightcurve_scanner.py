import argparse
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import astropy.units as u
import boto3
import lightkurve as lk
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares

try:
    from src.storage import read_latest_silver_parquet
except ImportError:
    from storage import read_latest_silver_parquet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.lightcurve")

DEFAULT_CACHE_DIR = Path("data/bronze/mast_cache")
MIN_SDE_THRESHOLD = 7.0
PERIOD_MATCH_TOLERANCE = 0.05  # 5% relative tolerance against catalog period


def run_bls_on_lightcurve(
    time_days: np.ndarray,
    flux: np.ndarray,
    min_period: float = 0.5,
    max_period: float = 100.0,
) -> dict[str, Any]:
    """Run an Astropy Box Least Squares (BLS) periodogram on a cleaned light curve."""
    mask = np.isfinite(time_days) & np.isfinite(flux)
    t = time_days[mask]
    y = flux[mask]

    if len(t) < 50:
        return {
            "bls_status": "insufficient_cadences",
            "bls_period_days": None,
            "bls_duration_hours": None,
            "bls_depth_ppm": None,
            "bls_sde": None,
            "bls_verified": False,
        }

    baseline = float(np.max(t) - np.min(t))
    effective_max_period = min(max_period, max(min_period + 0.5, baseline * 0.8))

    durations = np.linspace(0.02, 0.25, 12) * u.day
    bls = BoxLeastSquares(t * u.day, y)
    period_grid = bls.autoperiod(
        durations,
        minimum_period=min_period * u.day,
        maximum_period=effective_max_period * u.day,
        frequency_factor=5.0
    )
    results = bls.power(period_grid, durations)

    best_idx = int(np.argmax(results.power))
    best_period = float(results.period[best_idx].to_value(u.day))
    best_duration_hr = float(results.duration[best_idx].to_value(u.hour))
    best_depth_ppm = float(results.depth[best_idx] * 1e6)

    power_arr = np.asarray(results.power, dtype=float)
    power_std = float(np.std(power_arr))
    sde = float((power_arr[best_idx] - np.mean(power_arr)) / power_std) if power_std > 0 else 0.0

    return {
        "bls_status": "ok",
        "bls_period_days": round(best_period, 5),
        "bls_duration_hours": round(best_duration_hr, 3),
        "bls_depth_ppm": round(best_depth_ppm, 2),
        "bls_sde": round(sde, 2),
        "bls_verified": bool(sde >= MIN_SDE_THRESHOLD and best_depth_ppm > 0),
    }


def scan_tic_lightcurve(
    tic_id: str | int,
    catalog_period: float | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_sectors: int = 3,
) -> dict[str, Any]:
    """Download TESS light curves from MAST for a TIC ID, detrend, and run BLS."""
    clean_tic = str(tic_id).strip().removeprefix("TIC").strip()
    target_label = f"TIC {clean_tic}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        search = lk.search_lightcurve(target_label, mission="TESS")
        if len(search) == 0:
            logger.info("No TESS light curves found on MAST for %s", target_label)
            return {
                "tic_id": clean_tic,
                "sectors_analyzed": 0,
                "bls_status": "no_mast_data",
                "bls_period_days": None,
                "bls_duration_hours": None,
                "bls_depth_ppm": None,
                "bls_sde": None,
                "period_match_catalog": None,
                "bls_verified": False,
            }

        # Prefer SPOC 2-min cadence when available, otherwise QLP/TESS-SPOC
        spoc_subset = search[search.author == "SPOC"]
        selected = spoc_subset[:max_sectors] if len(spoc_subset) > 0 else search[:max_sectors]

        lc_collection = selected.download_all(download_dir=str(cache_dir))
        if lc_collection is None or len(lc_collection) == 0:
            return {
                "tic_id": clean_tic,
                "sectors_analyzed": 0,
                "bls_status": "download_empty",
                "bls_period_days": None,
                "bls_duration_hours": None,
                "bls_depth_ppm": None,
                "bls_sde": None,
                "period_match_catalog": None,
                "bls_verified": False,
            }

        stitched = lc_collection.stitch().remove_nans().remove_outliers(sigma=5.0)
        flat_lc = stitched.flatten(window_length=401)

        max_search_period = 120.0
        if catalog_period and np.isfinite(catalog_period) and catalog_period > 0:
            max_search_period = max(100.0, float(catalog_period) * 1.25)

        bls_metrics = run_bls_on_lightcurve(
            time_days=flat_lc.time.value,
            flux=flat_lc.flux.value,
            max_period=max_search_period,
        )

        period_match: bool | None = None
        recovered = bls_metrics["bls_period_days"]
        if (
            recovered is not None
            and catalog_period is not None
            and np.isfinite(catalog_period)
            and catalog_period > 0
        ):
            rel_err = abs(recovered - float(catalog_period)) / float(catalog_period)
            period_match = bool(rel_err <= PERIOD_MATCH_TOLERANCE)

        return {
            "tic_id": clean_tic,
            "sectors_analyzed": len(selected),
            "period_match_catalog": period_match,
            **bls_metrics,
        }

    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        logger.warning("MAST light-curve scan failed for %s: %s", target_label, exc)
        return {
            "tic_id": clean_tic,
            "sectors_analyzed": 0,
            "bls_status": f"error: {type(exc).__name__}",
            "bls_period_days": None,
            "bls_duration_hours": None,
            "bls_depth_ppm": None,
            "bls_sde": None,
            "period_match_catalog": None,
            "bls_verified": False,
        }


def scan_silver_habitable_zone(
    limit: int | None = None,
    silver_bucket: str | None = None,
    max_sectors: int = 3,
) -> str:
    """Scan unconfirmed Habitable Zone TOIs in Silver Parquet and write enriched Parquet."""
    snapshot_date = datetime.now(UTC).strftime("%Y-%m-%d")
    df = read_latest_silver_parquet("tess_candidates", silver_bucket=silver_bucket)

    if "is_unconfirmed_pc" in df.columns:
        hz_df = df[df["is_unconfirmed_pc"] & df["is_habitable_zone"]].copy()
    else:
        hz_df = df[df["is_habitable_zone"]].copy()

    hz_df = hz_df.sort_values(
        by=["earth_similarity_index", "sy_dist"],
        ascending=[False, True],
        na_position="last",
    )
    if limit is not None:
        hz_df = hz_df.head(limit)

    logger.info("Scanning MAST light curves for %d Habitable Zone TOI candidates...", len(hz_df))

    scan_rows: list[dict[str, Any]] = []
    for _, row in hz_df.iterrows():
        tic_id = str(row["tic_id"]).strip()
        cat_period = row.get("pl_orbper")
        logger.info("Scanning TOI %s (TIC %s)...", row.get("toi"), tic_id)
        metrics = scan_tic_lightcurve(
            tic_id=tic_id,
            catalog_period=float(cat_period) if pd.notna(cat_period) else None,
            max_sectors=max_sectors,
        )
        metrics["toi"] = row.get("toi")
        scan_rows.append(metrics)

    bls_df = pd.DataFrame(scan_rows)
    enriched_df = hz_df.merge(bls_df, on=["tic_id", "toi"], how="left")

    target_bucket = (silver_bucket or os.getenv("SILVER_BUCKET_NAME", "")).strip()
    out_dir = Path("data/silver/tess_hz_vetted") / f"ingest_date={snapshot_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    local_path = out_dir / "tess_hz_vetted.parquet"
    enriched_df.to_parquet(local_path, index=False, compression="snappy")

    if target_bucket:
        s3_key = f"tess_hz_vetted/ingest_date={snapshot_date}/tess_hz_vetted.parquet"
        boto3.client("s3").upload_file(str(local_path), target_bucket, s3_key)
        uri = f"s3://{target_bucket}/{s3_key}"
        logger.info("Uploaded BLS-enriched Silver Parquet to %s", uri)
        return uri

    logger.info("Saved BLS-enriched Silver Parquet: %s", local_path)
    return str(local_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="TESS MAST Light-Curve & BLS Transit Scanner")
    parser.add_argument(
        "--tic-id",
        type=str,
        default=None,
        help="Scan a single TIC ID (including unalerted stars for potential CTOI discoveries)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of Habitable Zone TOIs to scan (default: all 57)",
    )
    parser.add_argument(
        "--max-sectors",
        type=int,
        default=3,
        help="Maximum TESS sectors to stitch per target (default: 3)",
    )
    args = parser.parse_args()

    if args.tic_id:
        result = scan_tic_lightcurve(tic_id=args.tic_id, max_sectors=args.max_sectors)
        print(pd.Series(result).to_string())
    else:
        scan_silver_habitable_zone(limit=args.limit, max_sectors=args.max_sectors)


if __name__ == "__main__":
    main()
