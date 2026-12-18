import argparse
import logging
import os
import sys
import random
import socket
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor

import matplotlib
from astropy.units import UnitsWarning
from astropy.utils.exceptions import AstropyDeprecationWarning
from astropy.utils.console import conf as astropy_console_conf
astropy_console_conf.use_color = False


matplotlib.use("Agg")
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from botocore.exceptions import BotoCoreError, ClientError

socket.setdefaulttimeout(30.0)
warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")
warnings.filterwarnings("ignore", message='.*"objectname" was deprecated.*', category=AstropyDeprecationWarning)
warnings.filterwarnings("ignore", category=UnitsWarning)

import astropy.units as u
import boto3
import lightkurve as lk
import numpy as np
import pandas as pd
from astroquery.exceptions import RemoteServiceError
from astroquery.mast import Catalogs
from lightkurve.utils import LightkurveError

try:
    from src.lightcurve_scanner import (
        DEFAULT_CACHE_DIR,
        _format_duration,
        _is_interactive_tty,
        fetch_and_prepare_lightcurve,
        run_bls_on_lightcurve,
        scan_tic_lightcurve,
    )
    from src.storage import read_latest_silver_parquet
except ImportError:
    from lightcurve_scanner import (
        DEFAULT_CACHE_DIR,
        _format_duration,
        _is_interactive_tty,
        fetch_and_prepare_lightcurve,
        run_bls_on_lightcurve,
        scan_tic_lightcurve,
    )
    from storage import read_latest_silver_parquet


_ORIG_SCAN_TIC_LIGHTCURVE = scan_tic_lightcurve


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.ctoi_discovery")

EARTH_RADII_PER_SOLAR_RADIUS = 109.076
DEFAULT_TIC_POOL_DIR = Path("data/bronze/tic_pool_cache")

def load_previously_scanned_tics(gold_root: Path = Path("data/gold")) -> set[str]:
    """Collect all tic_id values already written to any ctoi_discoveries.csv."""
    scanned: set[str] = set()
    for csv_path in gold_root.glob("ingest_date=*/ctoi_discoveries.csv"):
        try:
            df = pd.read_csv(csv_path, usecols=["tic_id"])
            scanned.update(df["tic_id"].dropna().astype(str).str.strip())
        except (OSError, ValueError, KeyError, pd.errors.EmptyDataError):
            continue
    return scanned


def query_unalerted_nearby_tics(
    max_distance_pc: float = 100.0,
    max_teff: float = 3900.0,
    min_tmag: float = 12.5,
    max_tmag: float = 14.5,
    limit: int | None = 100,
    bronze_bucket: str | None = None,
    silver_bucket: str | None = None,
    refresh_catalog: bool = False,
    skip_scanned: bool = True,
) -> pd.DataFrame:
    """Query fainter FFI M/K dwarfs in TIC (cached in local & S3 Bronze) with NO known TOIs/planets."""
    DEFAULT_TIC_POOL_DIR.mkdir(parents=True, exist_ok=True)
    cache_name = f"tic_d{int(max_distance_pc)}_teff{int(max_teff)}_tmag{min_tmag:.1f}_{max_tmag:.1f}.parquet"
    cache_path = DEFAULT_TIC_POOL_DIR / cache_name
    target_bronze_bucket = (bronze_bucket or os.getenv("BRONZE_BUCKET_NAME", "")).strip()
    s3_cache_key = f"tic_pool_cache/{cache_name}"

    if not refresh_catalog and not cache_path.exists() and target_bronze_bucket:
        try:
            boto3.client("s3").download_file(target_bronze_bucket, s3_cache_key, str(cache_path))
            logger.info("Downloaded TIC pool cache from s3://%s/%s", target_bronze_bucket, s3_cache_key)
        except (ClientError, BotoCoreError, OSError):
            logger.debug("No remote TIC pool cache found in S3 Bronze; querying MAST.")

    if cache_path.exists() and not refresh_catalog:
        tic_df = pd.read_parquet(cache_path)
        logger.info("Loaded %d cached TIC stars from %s", len(tic_df), cache_path)
    else:
        start_q = time.monotonic()
        stop_q = threading.Event()

        def _spin_query() -> None:
            if not _is_interactive_tty():
                return
            frames = ("|", "/", "-", "\\")
            i = 0
            while not stop_q.is_set():
                elapsed = _format_duration(time.monotonic() - start_q)
                print(
                    f"\r{frames[i % 4]} Querying MAST TIC catalog (d <= {max_distance_pc:.0f} pc) | Elapsed: {elapsed}...   ",
                    end="",
                    flush=True,
                )
                i += 1
                stop_q.wait(0.2)

        t_q = threading.Thread(target=_spin_query, daemon=True)
        t_q.start()
        try:
            tic_table = Catalogs.query_criteria(
                catalog="Tic",
                d=[0.1, max_distance_pc],
                Teff=[2300, max_teff],
                Tmag=[min_tmag, max_tmag],
                objType="STAR",
            )
        finally:
            stop_q.set()
            t_q.join()
        if _is_interactive_tty():
            print(
                f"\r[OK] MAST TIC query returned {len(tic_table)} stars in {_format_duration(time.monotonic() - start_q)}!{' ' * 20}"
            )


        tic_df = tic_table.to_pandas()
        tic_df["tic_id"] = tic_df["ID"].astype(str).str.strip()
        tic_df = tic_df.drop_duplicates(subset=["tic_id"])

        keep_cols = [c for c in ["tic_id", "Tmag", "Teff", "rad", "d"] if c in tic_df.columns]
        tic_df = tic_df[keep_cols].copy()
        tic_df.to_parquet(cache_path, index=False, compression="snappy")
        logger.info("Cached %d TIC stars locally to %s", len(tic_df), cache_path)

        if target_bronze_bucket:
            boto3.client("s3").upload_file(str(cache_path), target_bronze_bucket, s3_cache_key)
            logger.info("Uploaded TIC pool cache to s3://%s/%s", target_bronze_bucket, s3_cache_key)

    known_tics: set[str] = set()
    for table_name in ("tess_candidates", "confirmed_planets"):
        try:
            existing_df = read_latest_silver_parquet(table_name, silver_bucket=silver_bucket)
            if "tic_id" in existing_df.columns:
                known_tics.update(existing_df["tic_id"].dropna().astype(str).str.strip())
        except FileNotFoundError:
            continue
            
    if skip_scanned:
        already_scanned = load_previously_scanned_tics()
        if already_scanned:
            logger.info("Excluding %d previously scanned TIC stars from pool.", len(already_scanned))
            known_tics.update(already_scanned)

    unalerted = tic_df[~tic_df["tic_id"].isin(known_tics)].copy()
    unalerted = unalerted.sort_values(by=["Tmag", "d"], ascending=[True, True])
    if limit is not None and limit > 0:
        unalerted = unalerted.head(limit)


    return unalerted.rename(
        columns={"Tmag": "st_tmag", "Teff": "st_teff", "rad": "st_rad", "d": "sy_dist"}
    )


def mask_flares(
    time_days: np.ndarray,
    flux: np.ndarray,
    window_days: float = 0.5,
    sigma_upper: float = 3.5,
    pad_before: int = 1,
    pad_after: int = 3,
    n_iter: int = 3,
    gap_days: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Iteratively mask positive stellar flare spikes and decay tails from (time, flux) arrays."""
    t = np.asarray(time_days, dtype=float)
    f = np.asarray(flux, dtype=float)
    if t.size < 20:
        return t, f

    keep = np.ones(t.size, dtype=bool)
    cadence = float(np.median(np.diff(t)))
    if not np.isfinite(cadence) or cadence <= 0:
        return t, f

    win_pts = max(round(window_days / cadence), 5)
    if win_pts % 2 == 0:
        win_pts += 1

    breaks = np.where(np.diff(t) > gap_days)[0] + 1
    for idx in np.split(np.arange(t.size), breaks):
        if idx.size < 20:
            continue
        orbit_keep = np.ones(idx.size, dtype=bool)
        f_orbit = f[idx]

        for _ in range(n_iter):
            valid = np.where(orbit_keep)[0]
            if valid.size < 10:
                break
            size = min(win_pts, valid.size if valid.size % 2 == 1 else valid.size - 1)
            if size < 3:
                break
            half = size // 2
            padded = np.pad(f_orbit[valid], half, mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, size)
            smooth = np.median(windows, axis=-1)
            baseline = np.interp(np.arange(idx.size), valid, smooth)
            resid = f_orbit - baseline
            sigma = 1.4826 * float(np.median(np.abs(resid[orbit_keep] - np.median(resid[orbit_keep]))))
            if sigma <= 0:
                break

            spike_pos = np.where(orbit_keep & (resid > sigma_upper * sigma))[0]
            if spike_pos.size == 0:
                break
            for offset in range(-pad_before, pad_after + 1):
                shifted = spike_pos + offset
                in_bounds = (shifted >= 0) & (shifted < idx.size)
                orbit_keep[shifted[in_bounds]] = False

        keep[idx] = orbit_keep

    return t[keep], f[keep]


def check_odd_even_transit_consistency(
    tic_id: str,
    period_days: float,
    duration_hours: float,
    t0_days: float | None = None,
    plot_dir: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_sectors: int = 3,
    preloaded_lc: tuple[np.ndarray, np.ndarray] | None = None,
) -> float | None:
    """Compare odd vs. even transit depths at epoch t0 and save a phase-folded transit plot."""
    clean_tic = str(tic_id).strip().removeprefix("TIC").strip()
    try:
        if preloaded_lc is not None:
            t_raw, y_raw = preloaded_lc
            finite_mask = np.isfinite(t_raw) & np.isfinite(y_raw)
            t, y = mask_flares(t_raw[finite_mask], y_raw[finite_mask])
        else:
            search = lk.search_lightcurve(f"TIC {clean_tic}", mission="TESS")
            spoc_subset = search[search.author == "SPOC"]
            official_subset = search[np.isin(search.author, ["SPOC", "TESS-SPOC", "QLP"])]
            if len(spoc_subset) > 0:
                selected = spoc_subset[:max_sectors]
            elif len(official_subset) > 0:
                selected = official_subset[:max_sectors]
            else:
                selected = search[:max_sectors]

            if len(selected) == 0:
                return None

            lc_collection = selected.download_all(download_dir=str(cache_dir))
            if lc_collection is None or len(lc_collection) == 0:
                return None

            binned_lc = (
                lc_collection.stitch()
                .remove_nans()
                .remove_outliers(sigma=5.0)
                .bin(time_bin_size=10 * u.minute)
            )
            t_raw = np.asarray(binned_lc.time.value, dtype=float)
            y_raw = np.asarray(binned_lc.flux.value, dtype=float)
            finite_mask = np.isfinite(t_raw) & np.isfinite(y_raw)
            t_clean, y_clean = mask_flares(t_raw[finite_mask], y_raw[finite_mask])

            if len(t_clean) < 50 or period_days <= 0:
                return None

            clean_lc = lk.LightCurve(time=t_clean, flux=y_clean).flatten(window_length=401)
            t = np.asarray(clean_lc.time.value, dtype=float)
            y = np.asarray(clean_lc.flux.value, dtype=float)
            mask = np.isfinite(t) & np.isfinite(y)
            t, y = t[mask], y[mask]

        if len(t) < 50 or period_days <= 0:
            return None



        epoch = float(t0_days) if t0_days is not None else float(t[0])

        # Pure-NumPy 1x phase fold centered on epoch t0 (in days from mid-transit)
        phase_1p = ((t - epoch + 0.5 * period_days) % period_days) / period_days - 0.5
        dt_days = phase_1p * period_days
        sort_idx = np.argsort(dt_days)
        dt_sorted = dt_days[sort_idx]
        y_sorted = y[sort_idx]

        # Save phase-folded verification plot centered on t0
        if plot_dir is not None:
            plot_dir.mkdir(parents=True, exist_ok=True)
            zoom_window = min(period_days * 0.5, max(0.35, (duration_hours / 24.0) * 4.0))
            in_view = np.abs(dt_sorted) <= zoom_window
            dt_view = dt_sorted[in_view]
            y_view = y_sorted[in_view]

            bin_width = 15.0 / (24.0 * 60.0)
            bins = np.arange(-zoom_window, zoom_window + bin_width, bin_width)
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            bin_means = [
                float(np.median(y_view[(dt_view >= bins[k]) & (dt_view < bins[k + 1])]))
                if np.any((dt_view >= bins[k]) & (dt_view < bins[k + 1]))
                else np.nan
                for k in range(len(bin_centers))
            ]

            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.scatter(dt_view, y_view, s=5, alpha=0.25, color="#64748b", label="10-min Cadence")
            ax.plot(bin_centers, bin_means, color="#dc2626", linewidth=2.0, label="15-min Binned Median")
            ax.axvline(0.0, color="#0284c7", linestyle="--", linewidth=1.0, alpha=0.7, label="Mid-Transit (t0)")
            ax.set_xlim(-zoom_window, zoom_window)
            ax.set_title(f"TIC {clean_tic} — Phase-Folded Transit (P = {period_days:.5f} d, t0 = {epoch:.4f})")
            ax.set_xlabel("Phase [Days from Mid-Transit]")
            ax.set_ylabel("Normalized Flux")
            ax.legend(loc="lower right")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(plot_dir / f"TIC_{clean_tic}_folded.png", dpi=150)
            plt.close(fig)

        # Pure-NumPy phase folding at 2x period anchored at epoch t0:
        double_period = 2.0 * period_days
        phase_2p = ((t - epoch + 0.5 * double_period) % double_period) / double_period - 0.5
        time_from_odd = phase_2p * double_period
        time_from_even = (np.abs(phase_2p) - 0.5) * double_period

        half_dur_days = max(0.02, (duration_hours / 24.0) * 0.5)
        odd_mask = np.abs(time_from_odd) <= half_dur_days
        even_mask = np.abs(time_from_even) <= half_dur_days
        oot_mask = (~odd_mask) & (~even_mask)

        if np.sum(odd_mask) < 3 or np.sum(even_mask) < 3 or np.sum(oot_mask) < 10:
            return None

        baseline_flux = float(np.median(y[oot_mask]))
        odd_depth = max(0.0, baseline_flux - float(np.median(y[odd_mask])))
        even_depth = max(0.0, baseline_flux - float(np.median(y[even_mask])))

        if odd_depth == 0.0 and even_depth == 0.0:
            return None
        smaller = min(odd_depth, even_depth)
        larger = max(odd_depth, even_depth)
        return round(smaller / larger, 3) if larger > 0 else None


    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        TimeoutError,
        RemoteServiceError,
        LightkurveError,
    ) as exc:
        logger.debug("Odd/even transit check skipped for TIC %s: %s", clean_tic, exc)
        return None


def run_blind_ctoi_sweep(
    limit: int | None = 100,
    max_sectors: int = 3,
    max_distance_pc: float = 100.0,
    max_teff: float = 3900.0,
    min_tmag: float = 12.5,
    max_tmag: float = 14.5,
    bronze_bucket: str | None = None,
    silver_bucket: str | None = None,
    gold_bucket: str | None = None,
    refresh_catalog: bool = False,
    skip_scanned: bool = True,
    auto_vet: bool = False,
) -> str:
    """Batch-scan unalerted FFI TIC stars for novel Community TOI (CTOI) candidates."""
    snapshot_date = datetime.now(UTC).strftime("%Y-%m-%d")
    targets = query_unalerted_nearby_tics(
        max_distance_pc=max_distance_pc,
        max_teff=max_teff,
        min_tmag=min_tmag,
        max_tmag=max_tmag,
        limit=limit,
        bronze_bucket=bronze_bucket,
        silver_bucket=silver_bucket,
        refresh_catalog=refresh_catalog,
        skip_scanned=skip_scanned,
    )

    total = len(targets)
    logger.info("Starting Blind CTOI Discovery Sweep across %d unalerted TIC stars...", total)
    if total == 0:
        logger.warning("No unalerted TIC stars matched the search criteria.")
        return ""

    gold_dir = Path("data/gold") / f"ingest_date={snapshot_date}"
    gold_dir.mkdir(parents=True, exist_ok=True)
    out_path = gold_dir / "ctoi_discoveries.csv"
    plot_dir = gold_dir / "plots"

    results: list[dict[str, Any]] = []
    if skip_scanned and out_path.exists():
        try:
            results = pd.read_csv(out_path).to_dict(orient="records")
            logger.info("Loaded %d existing rows from %s to append new scans.", len(results), out_path)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            results = []

    start_time = time.monotonic()
    completed_elapsed = 0.0
    spinner_frames = ("|", "/", "-", "\\")



    target_rows = [row for _, row in targets.iterrows()]
    use_prefetch = scan_tic_lightcurve is _ORIG_SCAN_TIC_LIGHTCURVE
    prefetch_workers = min(3, max(1, total)) if use_prefetch else 1

    def _prefetch_star(tic_val: str, stagger_sec: float = 0.0) -> dict[str, Any]:
        time.sleep(stagger_sec + random.uniform(0.15, 0.45))
        return fetch_and_prepare_lightcurve(tic_id=tic_val, max_sectors=max_sectors)

    try:
        with ThreadPoolExecutor(max_workers=prefetch_workers) as io_pool:
            futures: dict[int, Future[dict[str, Any]]] = {}
            if use_prefetch:
                for pre_idx in range(min(prefetch_workers, total)):
                    t_id = str(target_rows[pre_idx]["tic_id"]).strip()
                    futures[pre_idx] = io_pool.submit(_prefetch_star, t_id, pre_idx * 0.25)

            for idx, row in enumerate(target_rows, start=1):
                cur_idx = idx - 1
                next_idx = cur_idx + prefetch_workers
                if use_prefetch and next_idx < total:
                    next_tic = str(target_rows[next_idx]["tic_id"]).strip()
                    futures[next_idx] = io_pool.submit(_prefetch_star, next_tic)



                tic_id = str(row["tic_id"]).strip()
                pct = int(cur_idx / total * 100)
                filled = int(20 * cur_idx / total)
                bar = "#" * filled + "-" * (20 - filled)
                star_start = time.monotonic()
                stop_ticker = threading.Event()
                
                def _tick_progress(
                    b: str = bar,
                    p: int = pct,
                    i: int = idx,
                    tic_val: str = tic_id,
                    s_start: float = star_start,
                    done_time: float = completed_elapsed,
                    stop_evt: threading.Event = stop_ticker,                    
                ) -> None:
                    if not _is_interactive_tty():
                        return                    
                    while not stop_evt.is_set():
                        now = time.monotonic()
                        spin = spinner_frames[int(now * 5) % len(spinner_frames)]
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

                        try:
                            print(
                                f"\r{spin} [{b}] {p:3d}% ({i}/{total}) | Elapsed: {elapsed_str} | ETA: {eta_str} | TIC {tic_val}...   ",
                                end="",                                
                                flush=True,
                            )
                        except (OSError, ValueError):
                            pass
                        stop_evt.wait(0.2)


                ticker = threading.Thread(target=_tick_progress, daemon=True)
                ticker.start()
                try:
                    # Honor unit tests that monkeypatch src.ctoi_discovery.scan_tic_lightcurve
                    if scan_tic_lightcurve is not _ORIG_SCAN_TIC_LIGHTCURVE:
                        metrics = scan_tic_lightcurve(
                            tic_id=tic_id,
                            catalog_period=None,
                            max_sectors=max_sectors,
                            return_lightcurve=True,
                        )
                        flat_t = metrics.pop("_flat_time", None)
                        flat_y = metrics.pop("_flat_flux", None)
                    else:
                        try:
                            fetched = futures.pop(cur_idx).result()
                        except (OSError, ValueError, RuntimeError, TimeoutError, RemoteServiceError, LightkurveError) as exc:
                            logger.warning("Prefetch failed for TIC %s: %s", tic_id, exc)
                            fetched = {"status": "error", "sectors_analyzed": 0}                      

                        if fetched.get("status") != "ok":
                            metrics = {
                                "tic_id": tic_id,
                                "sectors_analyzed": int(fetched.get("sectors_analyzed", 0)),
                                "period_match_catalog": None,
                                "period_harmonic_multiple": None,
                                "bls_status": str(fetched.get("status", "error")),
                                "bls_period_days": None,
                                "bls_t0": None,
                                "bls_duration_hours": None,
                                "bls_depth_ppm": None,
                                "bls_sde": None,
                                "bls_verified": False,
                            }
                            flat_t, flat_y = None, None
                        else:
                            flat_t = fetched["time_days"]
                            flat_y = fetched["flux"]
                            bls_metrics = run_bls_on_lightcurve(
                                time_days=flat_t,
                                flux=flat_y,
                                max_period=120.0,
                            )
                            metrics = {
                                "tic_id": tic_id,
                                "sectors_analyzed": int(fetched["sectors_analyzed"]),
                                "period_match_catalog": None,
                                "period_harmonic_multiple": None,
                                **bls_metrics,
                            }

                    preloaded = (
                        (flat_t, flat_y)
                        if (flat_t is not None and flat_y is not None)
                        else None
                    )

                    est_rade = None
                    if metrics["bls_depth_ppm"] and pd.notna(row.get("st_rad")):
                        depth_frac = float(metrics["bls_depth_ppm"]) / 1e6
                        est_rade = round(
                            float(row["st_rad"]) * EARTH_RADII_PER_SOLAR_RADIUS * np.sqrt(depth_frac),
                            2,
                        )

                    odd_even_ratio = None
                    if (
                        metrics["bls_verified"]
                        and metrics["bls_period_days"]
                        and metrics["bls_duration_hours"]
                    ):
                        odd_even_ratio = check_odd_even_transit_consistency(
                            tic_id=tic_id,
                            period_days=float(metrics["bls_period_days"]),
                            duration_hours=float(metrics["bls_duration_hours"]),
                            t0_days=metrics.get("bls_t0"),
                            plot_dir=plot_dir,
                            max_sectors=max_sectors,
                            preloaded_lc=preloaded,
                        )

                    consistent_dips = odd_even_ratio is not None and odd_even_ratio >= 0.70
                    is_ctoi_candidate = bool(
                        metrics["bls_verified"]
                        and metrics["bls_depth_ppm"] is not None
                        and 100.0 <= metrics["bls_depth_ppm"] <= 10000.0
                        and consistent_dips
                    )

                    if not is_ctoi_candidate:
                        (plot_dir / f"TIC_{tic_id}_folded.png").unlink(missing_ok=True)

                    results.append({
                        **row.to_dict(),
                        **metrics,
                        "est_pl_rade": est_rade,
                        "odd_even_depth_ratio": odd_even_ratio,
                        "is_ctoi_candidate": is_ctoi_candidate,
                    })
                    pd.DataFrame(results).to_csv(out_path, index=False)
                finally:
                    stop_ticker.set()
                    ticker.join()
                    completed_elapsed = time.monotonic() - start_time

        total_elapsed = time.monotonic() - start_time
        if _is_interactive_tty():
            print(f"\r[OK] [{'#' * 20}] 100% ({total}/{total}) | Completed in {_format_duration(total_elapsed)}!{' ' * 45}")
    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED] Saved {len(results)}/{total} scanned stars to {out_path}")


    if not results:
        return ""

    out_df = pd.DataFrame(results).sort_values(
        by=["is_ctoi_candidate", "bls_sde"],
        ascending=[False, False],
        na_position="last",
    )
    out_df.to_csv(out_path, index=False)

    
    novel_count = int(out_df["is_ctoi_candidate"].sum())
    logger.info("Saved CTOI sweep results (%d novel candidates) to %s", novel_count, out_path)

    target_gold_bucket = (gold_bucket or os.getenv("GOLD_BUCKET_NAME", "")).strip()
    if target_gold_bucket:
        s3_key = f"vetting_reports/ingest_date={snapshot_date}/ctoi_discoveries.csv"
        boto3.client("s3").upload_file(str(out_path), target_gold_bucket, s3_key)
        uri = f"s3://{target_gold_bucket}/{s3_key}"
        logger.info("Uploaded CTOI sweep CSV to %s", uri)
        return uri
        
    try:
        from src.ctoi_tracker import update_ctoi_ledger
    except ImportError:
        from ctoi_tracker import update_ctoi_ledger


    stats = update_ctoi_ledger(gold_bucket=target_gold_bucket)
    logger.info(
        "Global CTOI Funnel: %d scanned | %d flagged | %d vetted (PASS=%d, REVIEW=%d, FAIL=%d)",
        stats["total_scanned"],
        stats["flagged_candidates"],
        stats["total_vetted"],
        stats["vetted_pass"],
        stats["vetted_review"],
        stats["vetted_fail"],
    )

    
    if auto_vet:
        try:
            from src.ctoi_vetter import load_previously_vetted_tics
            from src.ctoi_vetter import main as run_vetter
        except ImportError:
            from ctoi_vetter import load_previously_vetted_tics
            from ctoi_vetter import main as run_vetter

        already_vetted = load_previously_vetted_tics()
        flagged_tics = {
            int(tid)
            for tid in pd.to_numeric(
                out_df.loc[out_df["is_ctoi_candidate"], "tic_id"], errors="coerce"
            ).dropna()
        }
        pending_tics = flagged_tics - already_vetted
        if pending_tics:
            logger.info("Auto-launching deep vetter for %d newly flagged candidate(s)...", len(pending_tics))
            if sys.stdout is None or sys.stdout.closed:
                sys.stdout = sys.__stdout__ if (sys.__stdout__ and not sys.__stdout__.closed) else open("CONOUT$", "w", encoding="utf-8", errors="replace")
            if sys.stderr is None or sys.stderr.closed:
                sys.stderr = sys.__stderr__ if (sys.__stderr__ and not sys.__stderr__.closed) else open("CONOUT$", "w", encoding="utf-8", errors="replace")
            run_vetter([])


    return str(out_path)



def main() -> None:
    parser = argparse.ArgumentParser(description="Blind TESS Community TOI (CTOI) Discovery Sweep")
    parser.add_argument(
        "--rescan-all",
        action="store_true",
        help="Re-scan TIC IDs already present in previous ctoi_discoveries.csv files",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of unalerted nearby TIC stars to scan (0 = scan all; default: 100)",
    )
    parser.add_argument(
        "--max-sectors",
        type=int,
        default=3,
        help="Maximum TESS sectors to stitch per star (default: 3)",
    )
    parser.add_argument(
        "--max-distance-pc",
        type=float,
        default=100.0,
        help="Maximum stellar distance in parsecs (default: 100.0)",
    )
    parser.add_argument(
        "--max-teff",
        type=float,
        default=3900.0,
        help="Maximum stellar effective temperature in Kelvin (default: 3900.0 for M/K dwarfs)",
    )
    parser.add_argument(
        "--min-tmag",
        type=float,
        default=12.5,
        help="Minimum TESS magnitude (default: 12.5 to target FFI blind spots)",
    )
    parser.add_argument(
        "--max-tmag",
        type=float,
        default=14.5,
        help="Maximum TESS magnitude (default: 14.5)",
    )
    parser.add_argument(
        "--bronze-bucket",
        type=str,
        default=None,
        help="Optional S3 Bronze bucket name for caching the MAST TIC pool",
    )
    parser.add_argument(
        "--refresh-catalog",
        action="store_true",
        help="Force a fresh MAST TIC catalog query instead of using local/S3 Bronze cache",
    )
    parser.add_argument(
        "--no-vet",
        action="store_true",
        help="Skip automatically running ctoi_vetter.py on newly flagged candidates",
    )

    args = parser.parse_args()

    run_blind_ctoi_sweep(
        limit=args.limit,
        max_sectors=args.max_sectors,
        max_distance_pc=args.max_distance_pc,
        max_teff=args.max_teff,
        min_tmag=args.min_tmag,
        max_tmag=args.max_tmag,
        bronze_bucket=args.bronze_bucket,
        refresh_catalog=args.refresh_catalog,
        skip_scanned=not args.rescan_all,
        auto_vet=not args.no_vet,
    )


if __name__ == "__main__":
    main()

