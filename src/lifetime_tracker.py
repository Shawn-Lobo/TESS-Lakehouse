import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from src.storage import read_latest_silver_parquet
except ImportError:
    from storage import read_latest_silver_parquet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.lifetime")

DEFAULT_CSV_PATH = Path("data/tess_lifetime_records.csv")
DEFAULT_MD_PATH = Path("data/LIFETIME_DISCOVERIES.md")

LIFETIME_COLUMNS = [
    "tic_id",
    "toi",
    "tfopwg_disp",
    "is_unconfirmed_pc",
    "planet_class",
    "is_habitable_zone",
    "is_rocky_candidate",
    "is_earth_like_candidate",
    "earth_similarity_index",
    "pl_rade",
    "pl_orbper",
    "pl_insol",
    "pl_eqt",
    "st_teff",
    "st_rad",
    "sy_dist",
    "stellar_luminosity_solar",
    "first_seen_date",
    "last_seen_date",
    "rowupdate",
]

BOOL_COLUMNS = [
    "is_unconfirmed_pc",
    "is_habitable_zone",
    "is_rocky_candidate",
    "is_earth_like_candidate",
]

NUMERIC_COLUMNS = [
    "earth_similarity_index",
    "pl_rade",
    "pl_orbper",
    "pl_insol",
    "pl_eqt",
    "st_teff",
    "st_rad",
    "sy_dist",
    "stellar_luminosity_solar",
]

TFOPWG_DISPOSITION_LEGEND: dict[str, str] = {
    "PC": "Planet Candidate — strong transit signal awaiting follow-up vetting",
    "CP": "Confirmed Planet — verified via follow-up observations",
    "KP": "Known Planet — previously confirmed planet recovered by TESS",
    "FP": "False Positive — ruled out (e.g., eclipsing binary or background blend)",
    "APC": "Ambiguous Planet Candidate — inconclusive follow-up observations",
    "FA": "False Alarm — instrumental artifact or noise, not astrophysical",
    "Unknown": "Unassigned or missing TFOPWG disposition",
}


def _normalize_str_id(series: pd.Series, strip_tic: bool = False) -> pd.Series:
    """Normalize identifier strings cleanly without turning nulls into 'nan'."""
    cleaned = series.astype("string").str.strip()
    if strip_tic:
        cleaned = cleaned.str.replace("TIC ", "", regex=False).str.strip()
        cleaned = cleaned.str.replace(r"\.0$", "", regex=True)
    return cleaned.where(
        cleaned.notna() & ~cleaned.str.lower().isin({"", "nan", "none", "<na>"}),
        pd.NA,
    )


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure canonical column set and clean identifier/type normalization."""
    out = df.copy()
    for col in LIFETIME_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA

    out["toi"] = _normalize_str_id(out["toi"])
    out = out[out["toi"].notna()].copy()
    out["tic_id"] = _normalize_str_id(out["tic_id"], strip_tic=True)

    for col in BOOL_COLUMNS:
        out[col] = out[col].astype("boolean").fillna(False).astype(bool)

    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["_dedup_tic"] = out["tic_id"].fillna("")
    out["_dedup_toi"] = out["toi"].astype(str)
    return out


def merge_lifetime_records(
    new_df: pd.DataFrame,
    existing_df: Optional[pd.DataFrame] = None,
    snapshot_date: Optional[str] = None,
) -> pd.DataFrame:
    """Merge new TESS candidates into lifetime records, deduplicated by (tic_id, toi)."""
    run_date = snapshot_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    incoming = _prepare_frame(new_df)
    incoming["last_seen_date"] = run_date
    incoming["first_seen_date"] = run_date

    first_seen_map: dict[tuple[str, str], str] = {}
    if existing_df is not None and not existing_df.empty:
        existing = _prepare_frame(existing_df)
        for tic_val, toi_val, existing_first in zip(
            existing["_dedup_tic"],
            existing["_dedup_toi"],
            existing["first_seen_date"],
        ):
            key = (tic_val, toi_val)
            if pd.notna(existing_first) and str(existing_first).strip():
                val = str(existing_first).strip()
                if key not in first_seen_map or val < first_seen_map[key]:
                    first_seen_map[key] = val
        combined = pd.concat([existing, incoming], ignore_index=True)
    else:
        combined = incoming

    deduped = combined.drop_duplicates(
        subset=["_dedup_tic", "_dedup_toi"],
        keep="last",
    ).copy()

    if first_seen_map:
        deduped["first_seen_date"] = [
            first_seen_map.get((t, o), str(fs) if pd.notna(fs) else run_date)
            for t, o, fs in zip(
                deduped["_dedup_tic"],
                deduped["_dedup_toi"],
                deduped["first_seen_date"],
            )
        ]

    deduped = deduped.sort_values(
        by=[
            "is_earth_like_candidate",
            "is_habitable_zone",
            "earth_similarity_index",
            "_dedup_toi",
        ],
        ascending=[False, False, False, True],
        na_position="last",
    )

    return deduped[LIFETIME_COLUMNS].reset_index(drop=True)


def _fmt_num(val, decimals: int = 2) -> str:
    """Format numeric values safely for Markdown tables."""
    if pd.isna(val):
        return "—"
    return f"{float(val):.{decimals}f}"


def render_lifetime_markdown(
    df: pd.DataFrame,
    updated_at: Optional[str] = None,
) -> str:
    """Generate a human-readable Markdown summary of lifetime TESS discoveries."""
    timestamp = updated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total_tois = len(df)
    non_null_tics = df["tic_id"].dropna()
    unique_stars = int(non_null_tics.nunique())
    toi_counts_per_star = non_null_tics.value_counts()
    multi_planet_stars = int((toi_counts_per_star > 1).sum())

    unconfirmed_pcs = int(df["is_unconfirmed_pc"].sum()) if total_tois else 0
    hz_count = int(df["is_habitable_zone"].sum()) if total_tois else 0
    earth_like_count = int(df["is_earth_like_candidate"].sum()) if total_tois else 0

    lines = [
        "# TESS Lifetime Discoveries Summary",
        "",
        f"*Last updated: {timestamp}*",
        "",
        "Deduplicated lifetime catalog of TESS Objects of Interest (`toi`) keyed by `(tic_id, toi)` so multi-planet candidate systems around the same host star are preserved.",
        "",
        "## Catalog Overview",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Total Unique TOIs Tracked | {total_tois:,} |",
        f"| Unique Host Stars (`tic_id`) | {unique_stars:,} |",
        f"| Multi-TOI Host Systems | {multi_planet_stars:,} |",
        f"| Unconfirmed Planet Candidates (`PC`) | {unconfirmed_pcs:,} |",
        f"| Habitable Zone Candidates | {hz_count:,} |",
        f"| Earth-Like Candidates (HZ + Rocky) | {earth_like_count:,} |",
        "",
    ]

    if total_tois and "tfopwg_disp" in df.columns:
        disp_counts = (
            df["tfopwg_disp"].fillna("Unknown").astype(str).value_counts().reset_index()
        )
        disp_counts.columns = ["Disposition", "Count"]
        lines.extend(
            [
                "## TFOPWG Disposition Breakdown",
                "",
                "| Disposition | Meaning | Count |",
                "| :--- | :--- | ---: |",
            ]
        )
        for row in disp_counts.itertuples(index=False):
            meaning = TFOPWG_DISPOSITION_LEGEND.get(
                row.Disposition,
                "Other TFOPWG disposition code",
            )
            lines.append(f"| `{row.Disposition}` | {meaning} | {int(row.Count):,} |")
        lines.append("")

    hz_df = df[df["is_habitable_zone"]].copy() if total_tois else df.copy()
    if not hz_df.empty:
        hz_df = hz_df.sort_values(
            by=["is_unconfirmed_pc", "earth_similarity_index", "sy_dist"],
            ascending=[False, False, True],
            na_position="last",
        ).head(20)
        lines.extend(
            [
                "## Top 20 Habitable Zone Candidates (Ranked by ESI)",
                "",
                "| TOI | TIC ID | Disp | Class | Radius (R_E) | Insol (S_E) | ESI | Dist (pc) | First Seen | Last Seen |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for row in hz_df.itertuples(index=False):
            tic_display = str(row.tic_id) if pd.notna(row.tic_id) else "—"
            disp_display = str(row.tfopwg_disp) if pd.notna(row.tfopwg_disp) else "—"
            class_display = str(row.planet_class) if pd.notna(row.planet_class) else "Unknown"
            lines.append(
                f"| {row.toi} | {tic_display} | `{disp_display}` | {class_display} | "
                f"{_fmt_num(row.pl_rade, 2)} | {_fmt_num(row.pl_insol, 2)} | "
                f"{_fmt_num(row.earth_similarity_index, 3)} | {_fmt_num(row.sy_dist, 1)} | "
                f"{row.first_seen_date} | {row.last_seen_date} |"
            )
        lines.append("")

    return "\n".join(lines)


def update_lifetime_records(
    silver_bucket: Optional[str] = None,
    csv_path: Path = DEFAULT_CSV_PATH,
    md_path: Path = DEFAULT_MD_PATH,
    snapshot_date: Optional[str] = None,
) -> tuple[str, str]:
    """Read latest Silver TESS candidates and update lifetime CSV and Markdown summary."""
    candidates_df = read_latest_silver_parquet("tess_candidates", silver_bucket=silver_bucket)

    existing_df: Optional[pd.DataFrame] = None
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path, dtype={"tic_id": "string", "toi": "string"})

    merged_df = merge_lifetime_records(
        candidates_df,
        existing_df=existing_df,
        snapshot_date=snapshot_date,
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(csv_path, index=False)
    logger.info("Saved %d deduplicated lifetime records to %s", len(merged_df), csv_path)

    md_content = render_lifetime_markdown(merged_df)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_content, encoding="utf-8")
    logger.info("Saved lifetime discoveries summary to %s", md_path)

    return str(csv_path), str(md_path)


if __name__ == "__main__":
    update_lifetime_records()
