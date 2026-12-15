"""Persistent lifetime funnel counter for CTOI discovery and deep-vetting runs."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger("tess_lakehouse.ctoi_funnel")

DEFAULT_GOLD_ROOT = Path("data/gold")
DEFAULT_TIC_POOL_DIR = Path("data/bronze/tic_pool_cache")
DEFAULT_FUNNEL_CSV = Path("data/ctoi_lifetime_funnel.csv")
DEFAULT_FUNNEL_MD = Path("data/CTOI_FUNNEL.md")


def _normalize_tic(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.removeprefix("TIC")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def _read_partitioned_csvs(gold_root: Path, filename: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(gold_root.glob(f"ingest_date=*/{filename}")):
        try:
            df = pd.read_csv(path)
            if not df.empty and "tic_id" in df.columns:
                df["_partition_date"] = path.parent.name.removeprefix("ingest_date=")
                frames.append(df)
        except (OSError, ValueError, pd.errors.EmptyDataError) as exc:
            logger.debug("Skipping unreadable %s: %s", path, exc)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined["tic_id"] = _normalize_tic(combined["tic_id"])
    combined = combined[combined["tic_id"].notna() & (combined["tic_id"] != "") & (combined["tic_id"] != "nan")]
    return combined.drop_duplicates(subset=["tic_id"], keep="last")


def _count_tic_pool_stars(pool_dir: Path = DEFAULT_TIC_POOL_DIR) -> int:
    """Count unique TIC stars across cached MAST TIC target pool Parquet files."""
    pool_tics: set[str] = set()
    for parquet_path in sorted(pool_dir.glob("*.parquet")):
        try:
            df = pd.read_parquet(parquet_path, columns=["tic_id"])
            cleaned = _normalize_tic(df["tic_id"])
            pool_tics.update(cleaned[cleaned.notna() & (cleaned != "") & (cleaned != "nan")])
        except (OSError, ValueError, KeyError) as exc:
            logger.debug("Skipping unreadable TIC pool %s: %s", parquet_path, exc)
    return len(pool_tics)


def compute_ctoi_funnel_stats(
    gold_root: Path = DEFAULT_GOLD_ROOT,
    pool_dir: Path = DEFAULT_TIC_POOL_DIR,
) -> dict[str, int]:
    """Compute deduplicated lifetime counts across the TIC pool, discovery, and vetting partitions."""
    tic_pool_total = _count_tic_pool_stars(pool_dir)
    disc = _read_partitioned_csvs(gold_root, "ctoi_discoveries.csv")
    vet = _read_partitioned_csvs(gold_root, "ctoi_vetted_results.csv")

    total_scanned = len(disc)
    remaining_unscanned = max(0, tic_pool_total - total_scanned)

    flagged_tics: set[str] = set()
    if not disc.empty and "is_ctoi_candidate" in disc.columns:
        flag_mask = disc["is_ctoi_candidate"].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
        flagged_tics = set(disc.loc[flag_mask, "tic_id"])

    vetted_tics: set[str] = set()
    n_pass = n_review = n_fail = 0
    if not vet.empty and "verdict" in vet.columns:
        vetted_tics = set(vet["tic_id"])
        verdicts = vet["verdict"].astype(str).str.strip().str.upper()
        n_pass = int((verdicts == "PASS").sum())
        n_review = int((verdicts == "REVIEW").sum())
        n_fail = int((verdicts == "FAIL").sum())

    pending_vetting = len(flagged_tics - vetted_tics)

    return {
        "tic_pool_total": tic_pool_total,
        "remaining_unscanned": remaining_unscanned,
        "total_scanned": total_scanned,
        "flagged_candidates": len(flagged_tics),
        "total_vetted": len(vetted_tics),
        "vetted_pass": n_pass,
        "vetted_review": n_review,
        "vetted_fail": n_fail,
        "pending_vetting": pending_vetting,
    }


def update_ctoi_funnel_ledger(
    gold_root: Path = DEFAULT_GOLD_ROOT,
    csv_path: Path = DEFAULT_FUNNEL_CSV,
    md_path: Path = DEFAULT_FUNNEL_MD,
    gold_bucket: str | None = None,
    pool_dir: Path = DEFAULT_TIC_POOL_DIR,
) -> dict[str, int]:
    """Recompute global CTOI funnel counts and write CSV + Markdown summary files."""
    stats = compute_ctoi_funnel_stats(gold_root, pool_dir=pool_dir)
    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    row = {"updated_at_utc": now_utc, **stats}

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    pool_pct = (stats["total_scanned"] / stats["tic_pool_total"] * 100.0) if stats["tic_pool_total"] else 0.0
    flag_rate = (stats["flagged_candidates"] / stats["total_scanned"] * 100.0) if stats["total_scanned"] else 0.0
    pass_rate = (stats["vetted_pass"] / stats["total_vetted"] * 100.0) if stats["total_vetted"] else 0.0

    md_lines = [
        "# TESS-Lakehouse Global CTOI Discovery & Vetting Funnel",
        "",
        f"_Last updated: {now_utc} (deduplicated by `tic_id` across all `data/gold/ingest_date=*` runs)._",
        "",
        "| Funnel Stage | Unique TIC Stars | Share |",
        "|---|---:|---:|",
        f"| **0. Cached MAST TIC Target Pool** (`d <= 100 pc`, M/K dwarfs) | {stats['tic_pool_total']:,} | {stats['remaining_unscanned']:,} remaining |",
        f"| **1. Blind Sweep Scanned** (`ctoi_discovery.py`) | {stats['total_scanned']:,} | {pool_pct:.2f}% of pool |",
        f"| **2. Flagged CTOI Candidates** (`is_ctoi_candidate == True`) | {stats['flagged_candidates']:,} | {flag_rate:.1f}% of scanned |",
        f"| **3. Deep-Vetted Total** (`ctoi_vetter.py`) | {stats['total_vetted']:,} | — |",
        f"| &nbsp;&nbsp;&nbsp;• **PASS** (ExoFOP Dossier Ready) | {stats['vetted_pass']:,} | {pass_rate:.1f}% of vetted |",
        f"| &nbsp;&nbsp;&nbsp;• **REVIEW** (Needs Manual Inspection) | {stats['vetted_review']:,} | — |",
        f"| &nbsp;&nbsp;&nbsp;• **FAIL** (Rejected False Positive) | {stats['vetted_fail']:,} | — |",
        f"| **4. Pending Deep Vetting** | {stats['pending_vetting']:,} | — |",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    target_bucket = (gold_bucket or os.getenv("GOLD_BUCKET_NAME", "")).strip()
    if target_bucket:
        try:
            s3 = boto3.client("s3")
            s3.upload_file(str(csv_path), target_bucket, f"funnel/{csv_path.name}")
            s3.upload_file(str(md_path), target_bucket, f"funnel/{md_path.name}")
        except (ClientError, BotoCoreError, OSError) as exc:
            logger.warning("S3 upload skipped for CTOI funnel ledger: %s", exc)

    return stats


if __name__ == "__main__":
    summary = update_ctoi_funnel_ledger()
    print(
        f"Global CTOI Funnel -> Pool: {summary['tic_pool_total']:,} "
        f"({summary['remaining_unscanned']:,} remaining) | "
        f"Scanned: {summary['total_scanned']} | "
        f"Flagged: {summary['flagged_candidates']} | "
        f"Vetted: {summary['total_vetted']} "
        f"(PASS: {summary['vetted_pass']}, REVIEW: {summary['vetted_review']}, FAIL: {summary['vetted_fail']}) | "
        f"Pending: {summary['pending_vetting']}"
    )
