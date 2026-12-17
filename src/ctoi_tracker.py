"""Persistent lifetime funnel counter for CTOI discovery and deep-vetting runs."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger("tess_lakehouse.ctoi_funnel")

DEFAULT_GOLD_ROOT = Path("data/gold")
DEFAULT_TIC_POOL_DIR = Path("data/bronze/tic_pool_cache")
DEFAULT_FUNNEL_CSV = Path("data/ctoi_tracker.csv")
DEFAULT_FUNNEL_MD = Path("data/CTOI_TRACKER.md")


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


def _normalize_single_tic(tic_id: str | int) -> str:
    return str(tic_id).strip().removeprefix("TIC").strip().removesuffix(".0")


def get_review_candidates(gold_root: Path = DEFAULT_GOLD_ROOT) -> pd.DataFrame:
    """Return deduplicated vetted rows currently marked REVIEW across all Gold partitions."""
    vet = _read_partitioned_csvs(gold_root, "ctoi_vetted_results.csv")
    if vet.empty or "verdict" not in vet.columns:
        return pd.DataFrame()
    mask = vet["verdict"].astype(str).str.strip().str.upper() == "REVIEW"
    return vet.loc[mask].copy()


def _write_manual_pass_dossier(row: dict[str, object], out_dir: Path, note: str | None = None) -> Path:
    """Generate an ExoFOP submission dossier when a REVIEW candidate is promoted to PASS."""
    tic = _normalize_single_tic(row.get("tic_id", ""))
    dossier_path = out_dir / f"ctoi_dossier_TIC{tic}.md"
    lines = [
        f"# ExoFOP-TESS CTOI Candidate Submission Dossier — TIC {tic}",
        "",
        f"**Verdict:** `PASS` (Manual Review Promotion on {datetime.now(UTC).strftime('%Y-%m-%d')})",
    ]
    if note:
        lines.append(f"**Reviewer Note:** {note.strip()}")
    lines.extend([
        "",
        "## Ephemeris & Transit Parameters",
        "| Parameter | Value |",
        "|---|---|",
        f"| **TIC ID** | `{tic}` |",
        f"| **Refined Period (days)** | `{row.get('refined_period', row.get('input_period', 'N/A'))}` |",
        f"| **Epoch T0 (BTJD)** | `{row.get('refined_t0_btjd', 'N/A')}` |",
        f"| **Epoch T0 (BJD_TDB)** | `{row.get('refined_t0_bjd', 'N/A')}` |",
        f"| **Duration (hours)** | `{row.get('duration_hr', 'N/A')}` |",
        f"| **Depth (ppm)** | `{row.get('depth_ppm', 'N/A')}` |",
        f"| **Stacked Transit SNR** | `{row.get('stacked_snr', 'N/A')}` |",
        f"| **Sectors Analyzed** | `{row.get('sectors', 'N/A')}` ({row.get('n_sectors', 'N/A')} sector(s)) |",
        "",
        "## Automated Vetting Check Summary",
    ])
    for key, val in row.items():
        if key.endswith(("_status", "_detail")):
            lines.append(f"- **{key}:** {val}")
    lines.append("")
    dossier_path.write_text("\n".join(lines), encoding="utf-8")
    return dossier_path


def _write_manual_pass_ctoi_csv(row: dict[str, object], out_dir: Path, note: str | None = None) -> Path:
    """Generate an ExoFOP-TESS bulk CTOI upload CSV (TIC<id>_0X_ctoi.csv) on manual PASS promotion."""
    import math

    tic_str = _normalize_single_tic(row.get("tic_id", ""))
    tic_id = int(tic_str)

    raw_existing = pd.to_numeric(row.get("exofop_same_tic_entries"), errors="coerce")
    signal_idx = (int(raw_existing) if pd.notna(raw_existing) else 0) + 1
    proposed_ctoi = f"{tic_id}.{signal_idx:02d}"

    period = pd.to_numeric(row.get("refined_period") or row.get("input_period"), errors="coerce")
    t0_bjd = pd.to_numeric(row.get("refined_t0_bjd"), errors="coerce")
    dur_hr = pd.to_numeric(row.get("duration_hr"), errors="coerce")
    depth_ppm = pd.to_numeric(row.get("depth_ppm"), errors="coerce")
    snr = pd.to_numeric(row.get("stacked_snr"), errors="coerce")

    eff_snr = max(float(snr), 1.0) if pd.notna(snr) else 1.0
    t0_err = round((float(dur_hr) / 24.0) / (2.0 * eff_snr), 6) if pd.notna(dur_hr) else ""
    n_dips = pd.to_numeric(row.get("n_epochs_dip"), errors="coerce")
    period_err = (
        round(math.sqrt(2.0) * t0_err / max(int(n_dips) - 1, 1), 6)
        if t0_err != "" and pd.notna(n_dips) and int(n_dips) >= 2
        else t0_err
    )
    dur_err_hr = round(float(dur_hr) / eff_snr, 3) if pd.notna(dur_hr) else ""
    depth_err_ppm = round(float(depth_ppm) / eff_snr, 1) if pd.notna(depth_ppm) else ""

    st_tmag = pd.to_numeric(row.get("ctx_st_tmag") or row.get("ctx_Tmag"), errors="coerce")
    st_teff = pd.to_numeric(row.get("ctx_st_teff") or row.get("ctx_Teff"), errors="coerce")
    st_rad = pd.to_numeric(row.get("ctx_st_rad") or row.get("ctx_rad"), errors="coerce")
    st_mass = pd.to_numeric(row.get("ctx_mass"), errors="coerce")
    est_rade = pd.to_numeric(row.get("ctx_est_pl_rade"), errors="coerce")
    if pd.isna(est_rade) and pd.notna(st_rad) and pd.notna(depth_ppm) and float(depth_ppm) > 0:
        est_rade = round(float(st_rad) * 109.076 * math.sqrt(float(depth_ppm) / 1e6), 2)

    eff_mass = float(st_mass) if pd.notna(st_mass) and float(st_mass) > 0 else (
        float(st_rad) if pd.notna(st_rad) and float(st_rad) > 0 else None
    )
    insol_earth = None
    teq_k = None
    if (
        eff_mass is not None
        and pd.notna(period)
        and float(period) > 0
        and pd.notna(st_rad)
        and float(st_rad) > 0
        and pd.notna(st_teff)
        and float(st_teff) > 0
    ):
        a_au = (eff_mass * ((float(period) / 365.25) ** 2)) ** (1.0 / 3.0)
        lum_sun = (float(st_rad) ** 2) * ((float(st_teff) / 5772.0) ** 4)
        insol_earth = round(lum_sun / (a_au ** 2), 2)
        teq_k = round(
            float(st_teff) * math.sqrt((float(st_rad) * 0.00465047) / (2.0 * a_au)) * (0.7 ** 0.25),
            1,
        )

    vetted_on = str(row.get("vetted_on") or datetime.now(UTC).strftime("%Y-%m-%d"))
    note_suffix = f" Reviewer note: {note.strip()}." if note and note.strip() else ""
    notes = (
        f"TESS-Lakehouse manual review PASS ({row.get('n_sectors', 'n/a')} sectors: {row.get('sectors', 'n/a')}; "
        f"SNR={row.get('stacked_snr', 'n/a')}; odd/even={row.get('odd_even_ratio', 'n/a')}; "
        f"centroid={row.get('centroid_shift_arcsec', 'n/a')} arcsec).{note_suffix}"
    )

    upload_row = {
        "TIC": tic_id,
        "CTOI": proposed_ctoi,
        "Disp": "PC",
        "Date": vetted_on,
        "User": "TESS-Lakehouse",
        "Group": "TFOP",
        "Tag": "TESS-Lakehouse",
        "Prop Period": float(period) if pd.notna(period) else "",
        "Prop Period Err": period_err,
        "Prop Epoch": float(t0_bjd) if pd.notna(t0_bjd) else "",
        "Prop Epoch Err": t0_err,
        "Prop Duration": float(dur_hr) if pd.notna(dur_hr) else "",
        "Prop Duration Err": dur_err_hr,
        "Prop Depth": float(depth_ppm) if pd.notna(depth_ppm) else "",
        "Prop Depth Err": depth_err_ppm,
        "Prop Radius": float(est_rade) if pd.notna(est_rade) else "",
        "Prop Radius Err": "",
        "Prop Insolation": insol_earth if insol_earth is not None else "",
        "Prop Temp": teq_k if teq_k is not None else "",
        "Prop SNR": float(snr) if pd.notna(snr) else "",
        "Stellar Tmag": round(float(st_tmag), 4) if pd.notna(st_tmag) else "",
        "Stellar Teff": round(float(st_teff), 1) if pd.notna(st_teff) else "",
        "Stellar Radius": round(float(st_rad), 4) if pd.notna(st_rad) else "",
        "Stellar Mass": round(float(st_mass), 4) if pd.notna(st_mass) else "",
        "Notes": notes,
    }

    csv_path = out_dir / f"TIC{tic_id}_{signal_idx:02d}_ctoi.csv"
    pd.DataFrame([upload_row]).to_csv(csv_path, index=False)
    return csv_path


def reclassify_vetted_candidate(
    tic_id: str | int,
    new_verdict: str,
    note: str | None = None,
    gold_root: Path = DEFAULT_GOLD_ROOT,
    csv_path: Path = DEFAULT_FUNNEL_CSV,
    md_path: Path = DEFAULT_FUNNEL_MD,
    gold_bucket: str | None = None,
    pool_dir: Path = DEFAULT_TIC_POOL_DIR,
) -> Path:
    """Update a vetted candidate's verdict (PASS or FAIL) in its latest Gold CSV and refresh the funnel."""
    clean_tic = _normalize_single_tic(tic_id)
    verdict = new_verdict.strip().upper()
    if verdict not in {"PASS", "FAIL"}:
        raise ValueError(f"Verdict must be 'PASS' or 'FAIL', got {new_verdict!r}")

    matching_files = sorted(gold_root.glob("ingest_date=*/ctoi_vetted_results.csv"))
    target_csv: Path | None = None
    target_df: pd.DataFrame | None = None
    match_mask: pd.Series | None = None

    for path in reversed(matching_files):
        df = pd.read_csv(path)
        if df.empty or "tic_id" not in df.columns:
            continue
        mask = _normalize_tic(df["tic_id"]) == clean_tic
        if mask.any():
            target_csv = path
            target_df = df
            match_mask = mask
            break

    if target_csv is None or target_df is None or match_mask is None:
        raise FileNotFoundError(f"TIC {clean_tic} not found in any ctoi_vetted_results.csv under {gold_root}")

    target_df.loc[match_mask, "verdict"] = verdict
    if note:
        if "review_note" not in target_df.columns:
            target_df["review_note"] = ""
        target_df.loc[match_mask, "review_note"] = note.strip()

    target_df.to_csv(target_csv, index=False)

    if verdict == "PASS":
        latest_row = target_df.loc[match_mask].iloc[-1].to_dict()
        dossier_path = _write_manual_pass_dossier(latest_row, target_csv.parent, note=note)
        ctoi_csv_path = _write_manual_pass_ctoi_csv(latest_row, target_csv.parent, note=note)
        logger.info("Generated ExoFOP submission dossier: %s", dossier_path)
        logger.info("Generated ExoFOP CTOI upload CSV: %s", ctoi_csv_path)

        target_bucket = (gold_bucket or os.getenv("GOLD_BUCKET_NAME", "")).strip()
        if target_bucket:
            try:
                s3 = boto3.client("s3")
                for artifact in (dossier_path, ctoi_csv_path):
                    s3.upload_file(str(artifact), target_bucket, f"{target_csv.parent.name}/{artifact.name}")
            except (ClientError, BotoCoreError, OSError) as exc:
                logger.warning("S3 upload skipped for promoted PASS artifacts: %s", exc)

    update_ctoi_ledger(
        gold_root=gold_root,
        csv_path=csv_path,
        md_path=md_path,
        gold_bucket=gold_bucket,
        pool_dir=pool_dir,
    )
    return target_csv



def compute_ctoi_stats(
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


def update_ctoi_ledger(
    gold_root: Path = DEFAULT_GOLD_ROOT,
    csv_path: Path = DEFAULT_FUNNEL_CSV,
    md_path: Path = DEFAULT_FUNNEL_MD,
    gold_bucket: str | None = None,
    pool_dir: Path = DEFAULT_TIC_POOL_DIR,
) -> dict[str, int]:
    """Recompute global CTOI funnel counts and write CSV + Markdown summary files."""
    stats = compute_ctoi_stats(gold_root, pool_dir=pool_dir)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TESS-Lakehouse CTOI Funnel Ledger & Manual Review CLI")
    parser.add_argument("--list-review", action="store_true", help="List all vetted candidates marked REVIEW")
    parser.add_argument("--tic-id", type=str, default=None, help="TIC ID to reclassify (use with --verdict)")
    parser.add_argument(
        "--verdict",
        type=str,
        choices=["PASS", "FAIL", "pass", "fail"],
        default=None,
        help="New verdict for --tic-id (PASS or FAIL)",
    )
    parser.add_argument("--note", type=str, default=None, help="Optional reviewer note saved to CSV & dossier")
    args = parser.parse_args(argv)

    if args.list_review:
        review_df = get_review_candidates()
        if review_df.empty:
            print("No candidates currently marked REVIEW.")
        else:
            cols = [
                c
                for c in ["tic_id", "_partition_date", "refined_period", "depth_ppm", "stacked_snr", "n_sectors"]
                if c in review_df.columns
            ]
            print(review_df[cols].to_string(index=False))
        return 0

    if args.tic_id or args.verdict:
        if not (args.tic_id and args.verdict):
            parser.error("--tic-id and --verdict must be provided together.")
        updated_csv = reclassify_vetted_candidate(args.tic_id, args.verdict, note=args.note)
        print(f"Updated TIC {_normalize_single_tic(args.tic_id)} -> {args.verdict.upper()} in {updated_csv}")

    summary = update_ctoi_ledger()
    print(
        f"Global CTOI Funnel -> Pool: {summary['tic_pool_total']:,} "
        f"({summary['remaining_unscanned']:,} remaining) | "
        f"Scanned: {summary['total_scanned']} | "
        f"Flagged: {summary['flagged_candidates']} | "
        f"Vetted: {summary['total_vetted']} "
        f"(PASS: {summary['vetted_pass']}, REVIEW: {summary['vetted_review']}, FAIL: {summary['vetted_fail']}) | "
        f"Pending: {summary['pending_vetting']}"
    )
    return 0
  

if __name__ == "__main__":
    sys.exit(main())
