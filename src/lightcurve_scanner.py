import argparse
import logging
import os
import socket
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")

import astropy.units as u
import boto3
import lightkurve as lk
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from astropy.units import UnitsWarning
from astropy.utils.data import conf as astropy_data_conf
from astropy.utils.exceptions import AstropyDeprecationWarning
from astroquery.exceptions import RemoteServiceError
from lightkurve.utils import LightkurveError

socket.setdefaulttimeout(30.0)  # Prevent MAST HTTP requests from hanging forever

astropy_data_conf.compute_hash_block_size = 65536

warnings.filterwarnings("ignore", category=lk.LightkurveWarning)
warnings.filterwarnings("ignore", message='.*"objectname" was deprecated.*', category=AstropyDeprecationWarning,)
warnings.filterwarnings("ignore", category=UnitsWarning)


logging.getLogger("lightkurve").setLevel(logging.ERROR)
logging.getLogger("astroquery").setLevel(logging.ERROR)
_DOWNLOAD_LOCK = threading.Lock()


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


def _bls_chunk_worker(args: tuple[np.ndarray, np.ndarray, u.Quantity, u.Quantity]) -> np.ndarray:
    t_arr, y_arr, period_chunk, durations = args
    bls_local = BoxLeastSquares(t_arr * u.day, y_arr)
    return np.asarray(bls_local.power(period_chunk, durations).power, dtype=float)
    

def run_bls_on_lightcurve(
    time_days: np.ndarray,
    flux: np.ndarray,
    min_period: float = 0.5,
    max_period: float = 100.0,
) -> dict[str, Any]:
    """Run a two-stage coarse-to-fine Astropy BLS periodogram on a cleaned light curve."""
    mask = np.isfinite(time_days) & np.isfinite(flux)
    t = time_days[mask]
    y = flux[mask]

    if len(t) < 50:
        return {
            "bls_status": "insufficient_cadences",
            "bls_period_days": None,
            "bls_t0": None,
            "bls_duration_hours": None,
            "bls_depth_ppm": None,
            "bls_sde": None,
            "bls_verified": False,
        }

    baseline = float(np.max(t) - np.min(t))
    effective_max_period = min(max_period, max(min_period + 0.5, baseline * 0.8))

    durations = np.linspace(0.04, 0.25, 8) * u.day
    bls = BoxLeastSquares(t * u.day, y)

    # Stage 1: Wide search (use coarse grid only when baseline > 200d to prevent quadratic explosion)
    coarse_factor = 1.0 if baseline > 200.0 else 15.0
    coarse_grid = bls.autoperiod(
        durations,
        minimum_period=min_period * u.day,
        maximum_period=effective_max_period * u.day,
        frequency_factor=coarse_factor,
    )
    # Cap coarse grid at ~50,000 points so multi-year gaps finish in <5 seconds
    if len(coarse_grid) > 50000:
        step = max(1, len(coarse_grid) // 50000)
        coarse_grid = coarse_grid[::step]
        
    workers = min(60, os.cpu_count() or 1)    
    if workers > 1 and len(coarse_grid) >= 25000:
        chunks = np.array_split(coarse_grid, workers)
        tasks = [(t, y, chunk, durations) for chunk in chunks]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            chunk_results = list(pool.map(_bls_chunk_worker, tasks))
        coarse_power = np.concatenate(chunk_results)
    else:
        coarse_power = np.asarray(bls.power(coarse_grid, durations).power, dtype=float)

    coarse_mean = float(np.mean(coarse_power))
    coarse_std = float(np.std(coarse_power))

    # Stage 2: Fine zoom (freq_factor=15.0) around top 5 distinct candidate periods on long baselines
    if baseline > 200.0 and len(coarse_grid) > 0:
        coarse_periods_days = coarse_grid.to_value(u.day)
        ranked_indices = np.argsort(coarse_power)[::-1]
        top_candidates: list[float] = []
        for idx in ranked_indices:
            cand_p = float(coarse_periods_days[idx])
            if all(abs(cand_p - existing) / existing > 0.03 for existing in top_candidates):
                top_candidates.append(cand_p)
                if len(top_candidates) >= 5:
                    break

        best_power_val = -np.inf
        best_period = top_candidates[0]
        best_duration_hr = 0.0
        best_depth_ppm = 0.0

        for cand_p in top_candidates:
            zoom_min = max(min_period, cand_p * 0.98)
            zoom_max = min(effective_max_period, cand_p * 1.02)
            if zoom_max <= zoom_min:
                continue
            fine_grid = bls.autoperiod(
                durations,
                minimum_period=zoom_min * u.day,
                maximum_period=zoom_max * u.day,
                frequency_factor=15.0,
            )
            fine_res = bls.power(fine_grid, durations)
            fine_power = np.asarray(fine_res.power, dtype=float)
            f_idx = int(np.argmax(fine_power))
            if float(fine_power[f_idx]) > best_power_val:
                best_t0 = float(fine_res.transit_time[f_idx].to_value(u.day))
                best_power_val = float(fine_power[f_idx])
                best_period = float(fine_res.period[f_idx].to_value(u.day))
                best_duration_hr = float(fine_res.duration[f_idx].to_value(u.hour))
                best_depth_ppm = float(fine_res.depth[f_idx] * 1e6)

        sde = float((best_power_val - coarse_mean) / coarse_std) if coarse_std > 0 else 0.0
    else:
        best_idx = int(np.argmax(coarse_power))
        best_period = float(coarse_grid[best_idx].to_value(u.day))
        win_res = bls.power(u.Quantity([best_period], u.day), durations)
        best_t0 = float(win_res.transit_time[0].to_value(u.day))
        best_duration_hr = float(win_res.duration[0].to_value(u.hour))
        best_depth_ppm = float(win_res.depth[0] * 1e6)
        sde = float((coarse_power[best_idx] - coarse_mean) / coarse_std) if coarse_std > 0 else 0.0

    return {
        "bls_status": "ok",
        "bls_period_days": round(best_period, 5),
        "bls_t0": round(best_t0, 6),
        "bls_duration_hours": round(best_duration_hr, 3),
        "bls_depth_ppm": round(best_depth_ppm, 2),
        "bls_sde": round(sde, 2),
        "bls_verified": bool(sde >= MIN_SDE_THRESHOLD and best_depth_ppm > 0),
    }


def fetch_and_prepare_lightcurve(
    tic_id: str | int,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_sectors: int = 3,
) -> dict[str, Any]:
    """Download TESS light curves from MAST and return stitched, binned, flattened arrays."""
    clean_tic = str(tic_id).strip().removeprefix("TIC").strip()
    target_label = f"TIC {clean_tic}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        search = None
        for attempt in range(3):
            try:
                search = lk.search_lightcurve(target_label, mission="TESS")
                break
            except (
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
                TimeoutError,
                RemoteServiceError,
                LightkurveError,
            ):
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                raise

        if search is None or len(search) == 0:
            logger.info("No TESS light curves found on MAST for %s", target_label)
            return {"tic_id": clean_tic, "sectors_analyzed": 0, "status": "no_mast_data"}

        spoc_subset = search[search.author == "SPOC"]
        official_subset = search[np.isin(search.author, ["SPOC", "TESS-SPOC", "QLP"])]
        if len(spoc_subset) > 0:
            selected = spoc_subset[:max_sectors]
        elif len(official_subset) > 0:
            selected = official_subset[:max_sectors]
        else:
            selected = search[:max_sectors]

        lc_collection = None
        for attempt in range(3):
            try:
                with _DOWNLOAD_LOCK:
                    lc_collection = selected.download_all(download_dir=str(cache_dir))
                break
            except (
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
                TimeoutError,
                RemoteServiceError,
                LightkurveError,
            ):
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                raise

        if lc_collection is None or len(lc_collection) == 0:
            return {"tic_id": clean_tic, "sectors_analyzed": 0, "status": "download_empty"}

        stitched = (
            lc_collection.stitch()
            .remove_nans()
            .remove_outliers(sigma=5.0)
            .bin(time_bin_size=10 * u.minute)
        )
        flat_lc = stitched.flatten(window_length=401)
        return {
            "tic_id": clean_tic,
            "sectors_analyzed": len(selected),
            "status": "ok",
            "time_days": np.asarray(flat_lc.time.value, dtype=float),
            "flux": np.asarray(flat_lc.flux.value, dtype=float),
        }
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        TimeoutError,
        RemoteServiceError,
        LightkurveError,
    ) as exc:
        logger.warning("MAST light-curve download failed for %s: %s", target_label, exc)
        return {
            "tic_id": clean_tic,
            "sectors_analyzed": 0,
            "status": f"error: {type(exc).__name__}",
        }


def scan_tic_lightcurve(
    tic_id: str | int,
    catalog_period: float | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_sectors: int = 3,
    return_lightcurve: bool = False,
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
                "bls_t0": None,
                "bls_duration_hours": None,
                "bls_depth_ppm": None,
                "bls_sde": None,
                "period_match_catalog": None,
                "period_harmonic_multiple": None,
                "bls_verified": False,
            }

        # Prefer SPOC 2-min cadence, then official TESS-SPOC / QLP pipelines (avoid custom HLSP formats)
        spoc_subset = search[search.author == "SPOC"]
        official_subset = search[np.isin(search.author, ["SPOC", "TESS-SPOC", "QLP"])]
        if len(spoc_subset) > 0:
            selected = spoc_subset[:max_sectors]
        elif len(official_subset) > 0:
            selected = official_subset[:max_sectors]
        else:
            selected = search[:max_sectors]


        lc_collection = selected.download_all(download_dir=str(cache_dir))
        if lc_collection is None or len(lc_collection) == 0:
            return {
                "tic_id": clean_tic,
                "sectors_analyzed": 0,
                "bls_status": "download_empty",
                "bls_period_days": None,
                "bls_t0": None,
                "bls_duration_hours": None,
                "bls_depth_ppm": None,
                "bls_sde": None,
                "period_match_catalog": None,
                "period_harmonic_multiple": None,
                "bls_verified": False,
            }

        stitched = (
            lc_collection.stitch()
            .remove_nans()
            .remove_outliers(sigma=5.0)
            .bin(time_bin_size=10 * u.minute)
        )   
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
        harmonic_ratio: int | None = None
        recovered = bls_metrics["bls_period_days"]
        if (
            recovered is not None
            and catalog_period is not None
            and np.isfinite(catalog_period)
            and catalog_period > 0
            and recovered > 0
        ):
            cat_p = float(catalog_period)
            ratio = max(cat_p / recovered, recovered / cat_p)
            nearest_int = round(ratio)
            if 1 <= nearest_int <= 20:
                rel_err = abs(ratio - nearest_int) / nearest_int
                if rel_err <= PERIOD_MATCH_TOLERANCE:
                    period_match = True
                    harmonic_ratio = int(nearest_int)
                else:
                    period_match = False
            else:
                period_match = False

        result: dict[str, Any] = {
            "tic_id": clean_tic,
            "sectors_analyzed": len(selected),
            "period_match_catalog": period_match,
            "period_harmonic_multiple": harmonic_ratio,
            **bls_metrics,
        }
        if return_lightcurve:
            result["_flat_time"] = np.asarray(flat_lc.time.value, dtype=float)
            result["_flat_flux"] = np.asarray(flat_lc.flux.value, dtype=float)
        return result

        

    except (OSError, ValueError, TypeError, RuntimeError, TimeoutError, RemoteServiceError, LightkurveError) as exc:

        logger.warning("MAST light-curve scan failed for %s: %s", target_label, exc)
        return {
            "tic_id": clean_tic,
            "sectors_analyzed": 0,
            "bls_status": f"error: {type(exc).__name__}",
            "bls_period_days": None,
            "bls_t0": None,
            "bls_duration_hours": None,
            "bls_depth_ppm": None,
            "bls_sde": None,
            "period_match_catalog": None,
            "period_harmonic_multiple": None,
            "bls_verified": False,
        }


def _format_duration(seconds: float) -> str:
    """Format seconds as 'XX.Xs' (<60s), 'Xm YYs' (<1h), or 'Xh YYm ZZs' (>=1h)."""
    if seconds >= 3600.0:
        total_secs = int(seconds)
        hours, rem = divmod(total_secs, 3600)
        mins, secs = divmod(rem, 60)
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if seconds >= 60.0:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs:02d}s"
    return f"{seconds:4.1f}s"



def _is_interactive_tty() -> bool:
    """Return True only when stdout is an interactive terminal (False under pytest/CI)."""
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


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

    total = len(hz_df)
    logger.info("Scanning MAST light curves for %d Habitable Zone TOI candidates...", total)

    scan_rows: list[dict[str, Any]] = []
    start_time = time.monotonic()
    completed_elapsed = 0.0
        
    spinner_frames = ("|", "/", "-", "\\")

    for idx, (_, row) in enumerate(hz_df.iterrows(), start=1):
        tic_id = str(row["tic_id"]).strip()
        toi_label = row.get("toi")
        cat_period = row.get("pl_orbper")

        pct = int((idx - 1) / total * 100)
        filled = int(20 * (idx - 1) / total)
        bar = "#" * filled + "-" * (20 - filled)
        star_start = time.monotonic()


        stop_ticker = threading.Event()

        def _tick_progress(
            b: str = bar,
            p: int = pct,
            i: int = idx,
            toi_val: Any = toi_label,
            tic_val: str = tic_id,
            s_start: float = star_start,
            done_time: float = completed_elapsed,
            stop_evt: threading.Event = stop_ticker,
        ) -> None:
            if not _is_interactive_tty():
                return
            frame_idx = 0
            while not stop_evt.is_set():
                spin = spinner_frames[frame_idx % len(spinner_frames)]
                now = time.monotonic()
                elapsed_str = _format_duration(now - start_time)
                completed = i - 1
                
                if completed > 0:
                    avg_per_star = done_time / completed
                    remaining_stars = total - completed
                    eta_sec = (avg_per_star * remaining_stars) - (now - s_start)
                    eta_str = _format_duration(eta_sec) if eta_sec > 0 else "finishing..."
                else:
                    eta_str = "calculating..."                

                print(
                    f"\r{spin} [{b}] {p:3d}% ({i}/{total}) | Elapsed: {elapsed_str} | ETA: {eta_str} | TOI {toi_val} (TIC {tic_val})...   ",
                    end="",
                    flush=True,
                )
                frame_idx += 1
                stop_evt.wait(0.2)

        ticker = threading.Thread(target=_tick_progress, daemon=True)
        ticker.start()
        try:
            metrics = scan_tic_lightcurve(
                tic_id=tic_id,
                catalog_period=float(cat_period) if pd.notna(cat_period) else None,
                max_sectors=max_sectors,
            )
        finally:
            stop_ticker.set()
            ticker.join()
            completed_elapsed = time.monotonic() - start_time

        metrics["toi"] = toi_label
        scan_rows.append(metrics)

    total_elapsed = time.monotonic() - start_time
    if _is_interactive_tty():
        print(f"\r[OK] [{'#' * 20}] 100% ({total}/{total}) | Completed in {_format_duration(total_elapsed)}!{' ' * 45}")


    bls_df = pd.DataFrame(scan_rows)
    enriched_df = hz_df.merge(bls_df, on=["tic_id", "toi"], how="left")

    target_bucket = (silver_bucket or os.getenv("SILVER_BUCKET_NAME", "")).strip()
    out_dir = Path("data/silver/tess_hz_vetted") / f"ingest_date={snapshot_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    local_path = out_dir / "tess_hz_vetted.parquet"
    enriched_df.to_parquet(local_path, index=False, compression="snappy")

    # Export human-readable vetted summary CSV to Gold layer for GitHub & quick inspection
    gold_dir = Path("data/gold") / f"ingest_date={snapshot_date}"
    gold_dir.mkdir(parents=True, exist_ok=True)
    gold_csv_path = gold_dir / "hz_vetted_candidates.csv"
    enriched_df.to_csv(gold_csv_path, index=False)
    logger.info("Saved Gold vetted summary CSV: %s", gold_csv_path)

    gold_bucket = os.getenv("GOLD_BUCKET_NAME", "").strip()
    if gold_bucket:
        gold_s3_key = f"vetting_reports/ingest_date={snapshot_date}/hz_vetted_candidates.csv"
        boto3.client("s3").upload_file(str(gold_csv_path), gold_bucket, gold_s3_key)
        logger.info("Uploaded Gold vetted summary CSV to s3://%s/%s", gold_bucket, gold_s3_key)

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
        start_time = time.monotonic()
        stop_evt = threading.Event()

        def _spin_single() -> None:
            if not _is_interactive_tty():
                return
            frames = ("|", "/", "-", "\\")
            idx = 0
            while not stop_evt.is_set():
                elapsed = _format_duration(time.monotonic() - start_time)
                print(
                    f"\r{frames[idx % 4]} Scanning TIC {args.tic_id} | Elapsed: {elapsed}...   ",
                    end="",
                    flush=True,
                )
                idx += 1
                stop_evt.wait(0.2)

        t = threading.Thread(target=_spin_single, daemon=True)
        t.start()
        try:
            result = scan_tic_lightcurve(tic_id=args.tic_id, max_sectors=args.max_sectors)
        finally:
            stop_evt.set()
            t.join()

        total_elapsed = _format_duration(time.monotonic() - start_time)
        if _is_interactive_tty():
            print(f"\r[OK] TIC {args.tic_id} scanned in {total_elapsed}!{' ' * 25}")
        print(pd.Series(result).to_string())
    else:
        scan_silver_habitable_zone(limit=args.limit, max_sectors=args.max_sectors)


if __name__ == "__main__":
    main()
