import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

from src.bedrock_analyst import generate_local_fallback_report, invoke_bedrock_analyst
from src.ingest_nasa import fetch_tap_table, run_ingestion
from src.lambda_handler import lambda_handler
from src.lifetime_tracker import (
    merge_lifetime_records,
    render_lifetime_markdown,
    update_lifetime_records,
)
from src.lightcurve_scanner import run_bls_on_lightcurve
from src.transform_parquet import clean_dataset, compute_physics_features


def test_earth_like_planet_physics():
    """Verify Earth-analog values produce ESI ~ 1.0 and positive habitable zone flags."""
    sample = pd.DataFrame(
        [
            {
                "toi": "700.01",
                "tic_id": "TIC 150428135",
                "tfopwg_disp": "PC",
                "pl_rade": 1.0,
                "pl_insol": 1.0,
                "st_teff": 5778.0,
                "st_rad": 1.0,
                "sy_dist": 31.1,
            }
        ]
    )

    cleaned = clean_dataset(sample, "tess_candidates")
    row = cleaned.iloc[0]

    assert row["tic_id"] == "150428135"
    assert bool(row["is_unconfirmed_pc"]) is True
    assert bool(row["is_habitable_zone"]) is True
    assert bool(row["is_rocky_candidate"]) is True
    assert bool(row["is_earth_like_candidate"]) is True
    assert row["planet_class"] == "Earth-size"
    assert row["stellar_luminosity_solar"] == pytest.approx(1.0, rel=1e-3)
    assert row["earth_similarity_index"] == pytest.approx(1.0, rel=1e-3)


def test_hot_jupiter_excluded_from_habitable_zone():
    """Verify close-in gas giants are flagged correctly and excluded from Habitable Zone."""
    sample = pd.DataFrame(
        [
            {
                "pl_name": "Hot Jupiter b",
                "tic_id": "999999",
                "pl_rade": 12.5,
                "pl_insol": 450.0,
                "st_teff": 6100.0,
                "st_rad": 1.3,
                "sy_dist": 120.0,
            }
        ]
    )

    enriched = compute_physics_features(sample)
    row = enriched.iloc[0]

    assert bool(row["is_habitable_zone"]) is False
    assert bool(row["is_rocky_candidate"]) is False
    assert row["planet_class"] == "Gas Giant"


def test_clean_dataset_handles_missing_tic_and_partial_columns():
    """Missing TIC IDs remain null (not 'nan') and float-formatted IDs normalize cleanly."""
    sample = pd.DataFrame(
        [
            {"toi": "100.01", "tic_id": None, "tfopwg_disp": "PC", "pl_rade": 1.1},
            {"toi": "100.02", "tic_id": 150428135.0, "tfopwg_disp": "CP", "pl_rade": 1.5},
        ]
    )

    cleaned = clean_dataset(sample, "tess_candidates")
    assert pd.isna(cleaned.iloc[0]["tic_id"])
    assert cleaned.iloc[1]["tic_id"] == "150428135"
    assert bool(cleaned.iloc[0]["is_habitable_zone"]) is False


def test_bedrock_offline_fallback(monkeypatch):
    """Ensure Bedrock analyst runs safely in offline mode without AWS credentials."""
    monkeypatch.setenv("ENABLE_BEDROCK", "false")
    monkeypatch.setenv("USE_LOCAL_OLLAMA", "false")
    candidates = [
        {
            "toi": "700.01",
            "tic_id": "150428135",
            "planet_class": "Earth-size",
            "pl_rade": 1.04,
            "pl_insol": 0.87,
            "st_teff": 3480,
            "sy_dist": 31.1,
            "earth_similarity_index": 0.93,
        }
    ]

    report = invoke_bedrock_analyst(candidates)
    assert "TOI-700.01" in report
    assert "Earth Similarity Index" in report
    assert report == generate_local_fallback_report(candidates)


def test_bedrock_defaults_to_me_central_1_with_fallback(monkeypatch):
    """Bedrock tries me-central-1 first, then falls back to fallback region if it errors."""
    monkeypatch.setenv("ENABLE_BEDROCK", "true")
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("BEDROCK_REGION", raising=False)
    monkeypatch.setenv("BEDROCK_FALLBACK_REGION", "us-east-1")

    called_regions = []

    def fake_boto_client(service, region_name=None):
        called_regions.append(region_name)
        client = MagicMock()
        if region_name == "me-central-1":
            client.converse.side_effect = ClientError(
                {"Error": {"Code": "AccessDeniedException", "Message": "Model unavailable"}},
                "Converse",
            )
        else:
            client.converse.return_value = {
                "output": {"message": {"content": [{"text": "# Cloud Bedrock Brief"}]}}
            }
        return client

    monkeypatch.setattr("src.bedrock_analyst.boto3.client", fake_boto_client)
    candidates = [{"toi": "700.01", "tic_id": "150428135"}]
    report = invoke_bedrock_analyst(candidates)

    assert called_regions == ["me-central-1", "us-east-1"]
    assert report == "# Cloud Bedrock Brief"


def test_lifetime_tracker_preserves_multi_toi_host_and_deduplicates():
    """Multiple TOIs on the same host star are kept; repeat TOIs update while keeping first_seen."""
    day1 = pd.DataFrame(
        [
            {
                "tic_id": "TIC 150428135",
                "toi": "700.01",
                "tfopwg_disp": "PC",
                "is_unconfirmed_pc": True,
                "planet_class": "Earth-size",
                "is_habitable_zone": True,
                "is_rocky_candidate": True,
                "is_earth_like_candidate": True,
                "earth_similarity_index": 0.91,
                "pl_rade": 1.05,
                "pl_insol": 0.86,
                "sy_dist": 31.1,
            },
            {
                "tic_id": "TIC 150428135",
                "toi": "700.02",
                "tfopwg_disp": "PC",
                "is_unconfirmed_pc": True,
                "planet_class": "Sub-Neptune",
                "is_habitable_zone": False,
                "is_rocky_candidate": False,
                "is_earth_like_candidate": False,
                "earth_similarity_index": 0.42,
                "pl_rade": 2.6,
                "pl_insol": 5.2,
                "sy_dist": 31.1,
            },
        ]
    )

    first_catalog = merge_lifetime_records(day1, snapshot_date="2026-12-04")
    assert len(first_catalog) == 2
    assert set(first_catalog["toi"]) == {"700.01", "700.02"}

    day2 = pd.DataFrame(
        [
            {
                "tic_id": "150428135",
                "toi": "700.01",
                "tfopwg_disp": "CP",
                "is_unconfirmed_pc": False,
                "planet_class": "Earth-size",
                "is_habitable_zone": True,
                "is_rocky_candidate": True,
                "is_earth_like_candidate": True,
                "earth_similarity_index": 0.94,
                "pl_rade": 1.04,
                "pl_insol": 0.87,
                "sy_dist": 31.1,
            }
        ]
    )

    merged = merge_lifetime_records(day2, existing_df=first_catalog, snapshot_date="2026-12-11")
    assert len(merged) == 2
    toi_700_01 = merged[merged["toi"] == "700.01"].iloc[0]
    assert toi_700_01["tfopwg_disp"] == "CP"
    assert toi_700_01["earth_similarity_index"] == pytest.approx(0.94)
    assert toi_700_01["first_seen_date"] == "2026-12-04"
    assert toi_700_01["last_seen_date"] == "2026-12-11"

    md = render_lifetime_markdown(merged, updated_at="2026-12-11 06:00 UTC")
    assert "Multi-TOI Host Systems | 1" in md
    assert "Confirmed Planet" in md
    assert "700.01" in md


def test_update_lifetime_records_roundtrip(tmp_path, monkeypatch):
    """End-to-end local Parquet -> deduplicated CSV & Markdown generation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SILVER_BUCKET_NAME", raising=False)

    silver_dir = tmp_path / "data/silver/tess_candidates/ingest_date=2026-12-11"
    silver_dir.mkdir(parents=True)
    sample = clean_dataset(
        pd.DataFrame(
            [
                {
                    "toi": "700.01",
                    "tic_id": "TIC 150428135",
                    "tfopwg_disp": "PC",
                    "pl_rade": 1.04,
                    "pl_insol": 0.87,
                    "st_teff": 3480.0,
                    "st_rad": 0.42,
                    "sy_dist": 31.1,
                }
            ]
        ),
        "tess_candidates",
    )
    sample.to_parquet(silver_dir / "tess_candidates.parquet", index=False)

    csv_out, md_out = update_lifetime_records(snapshot_date="2026-12-11")
    assert (tmp_path / csv_out).exists()
    assert (tmp_path / md_out).exists()
    saved_df = pd.read_csv(tmp_path / csv_out)
    assert len(saved_df) == 1
    assert "TESS Lifetime Discoveries Summary" in (tmp_path / md_out).read_text(encoding="utf-8")


def test_ingest_local_mocked_tap(tmp_path, monkeypatch):
    """Mock NASA TAP HTTP responses and verify local Hive-partitioned Bronze CSV output."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BRONZE_BUCKET_NAME", raising=False)

    fake_response = MagicMock()
    fake_response.text = "col1,col2\nval1,val2\n"
    fake_response.raise_for_status.return_value = None

    fake_session = MagicMock()
    fake_session.post.return_value = fake_response
    monkeypatch.setattr("src.ingest_nasa.create_http_session", lambda: fake_session)

    csv_text = fetch_tap_table(fake_session, "confirmed_planets", "SELECT 1")
    assert "val1,val2" in csv_text

    outputs = run_ingestion()
    assert set(outputs.keys()) == {"confirmed_planets", "tess_candidates"}
    for path_str in outputs.values():
        assert (tmp_path / path_str).exists()

def test_run_bls_on_synthetic_transit() -> None:
    """Verify BLS periodogram recovers an injected synthetic planetary transit offline."""
    rng = np.random.default_rng(42)
    time_days = np.linspace(0.0, 27.4, 4000)  # Single TESS sector baseline (~27.4 days)
    flux = 1.0 + rng.normal(0.0, 0.0003, size=len(time_days))

    injected_period = 4.2
    injected_duration = 0.12  # ~2.88 hours
    injected_depth = 0.0025  # 2,500 ppm

    phase = (time_days % injected_period) / injected_period
    in_transit = phase < (injected_duration / injected_period)
    flux[in_transit] -= injected_depth

    result = run_bls_on_lightcurve(
        time_days=time_days,
        flux=flux,
        min_period=1.0,
        max_period=15.0,
    )

    assert result["bls_status"] == "ok"
    assert result["bls_verified"] is True
    assert result["bls_sde"] is not None and result["bls_sde"] > 7.0
    assert result["bls_period_days"] is not None
    assert abs(result["bls_period_days"] - injected_period) < 0.05
    assert result["bls_depth_ppm"] is not None and result["bls_depth_ppm"] > 1500.0

from unittest.mock import patch

from src.ctoi_discovery import (
    check_odd_even_transit_consistency,
    query_unalerted_nearby_tics,
    run_blind_ctoi_sweep,
)
from src.lightcurve_scanner import (
    scan_tic_lightcurve,
)


def _make_synthetic_transit_lc(
    period_days: float = 10.0,
    t0_days: float = 2.0,
    duration_hours: float = 2.4,
    depth_ppm: float = 3000.0,
    baseline_days: float = 60.0,
    cadence_minutes: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic synthetic light curve with box-shaped planetary transits."""
    rng = np.random.default_rng(42)
    step_days = cadence_minutes / (24.0 * 60.0)
    t = np.arange(0.0, baseline_days, step_days)
    y = 1.0 + rng.normal(0.0, 0.00025, size=len(t))

    half_dur_days = (duration_hours / 24.0) * 0.5
    phase = ((t - t0_days + 0.5 * period_days) % period_days) - 0.5 * period_days
    in_transit = np.abs(phase) <= half_dur_days
    y[in_transit] -= depth_ppm / 1e6
    return t, y


def test_run_bls_on_lightcurve_recovers_synthetic_planet() -> None:
    t, y = _make_synthetic_transit_lc(
        period_days=12.5,
        t0_days=3.1,
        duration_hours=2.4,
        depth_ppm=3500.0,
        baseline_days=75.0,
    )
    res = run_bls_on_lightcurve(time_days=t, flux=y, min_period=1.0, max_period=40.0)

    assert res["bls_status"] == "ok"
    assert res["bls_verified"] is True
    assert abs(res["bls_period_days"] - 12.5) / 12.5 < 0.01
    assert res["bls_t0"] is not None
    assert res["bls_sde"] >= 7.0
    assert 2500.0 <= res["bls_depth_ppm"] <= 4500.0


def test_run_bls_on_lightcurve_insufficient_cadences() -> None:
    t = np.linspace(0.0, 5.0, 20)
    y = np.ones_like(t)
    res = run_bls_on_lightcurve(time_days=t, flux=y)

    assert res["bls_status"] == "insufficient_cadences"
    assert res["bls_verified"] is False
    assert res["bls_period_days"] is None
    assert res["bls_t0"] is None


def test_scan_tic_lightcurve_detects_integer_harmonic_match(tmp_path) -> None:
    t, y = _make_synthetic_transit_lc(period_days=10.0, baseline_days=60.0)

    fake_lc = MagicMock()
    fake_lc.time.value = t
    fake_lc.flux.value = y

    fake_stitched = MagicMock()
    fake_stitched.remove_nans.return_value = fake_stitched
    fake_stitched.remove_outliers.return_value = fake_stitched
    fake_stitched.bin.return_value = fake_stitched
    fake_stitched.flatten.return_value = fake_lc

    fake_collection = MagicMock()
    fake_collection.__len__.return_value = 2
    fake_collection.stitch.return_value = fake_stitched

    fake_search = MagicMock()
    fake_search.__len__.return_value = 2
    fake_search.author = np.array(["SPOC", "SPOC"])
    fake_search.__getitem__.return_value = fake_search
    fake_search.download_all.return_value = fake_collection

    # Catalog reports 4x harmonic (40.0d) of the true 10.0d signal
    with patch("src.lightcurve_scanner.lk.search_lightcurve", return_value=fake_search):
        res = scan_tic_lightcurve(
            tic_id="123456789",
            catalog_period=40.0,
            cache_dir=tmp_path,
            max_sectors=2,
        )

    assert res["tic_id"] == "123456789"
    assert res["bls_verified"] is True
    assert res["period_match_catalog"] is True
    assert res["period_harmonic_multiple"] == 4


def test_query_unalerted_nearby_tics_filters_known_stars(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / "data" / "bronze" / "tic_pool_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "tic_d100_teff3900_tmag12.5_14.5.parquet"

    raw_tic_df = pd.DataFrame({
        "tic_id": ["111", "222", "333"],
        "Tmag": [12.6, 12.7, 12.8],
        "Teff": [3500.0, 3600.0, 3700.0],
        "rad": [0.45, 0.50, 0.40],
        "d": [45.0, 55.0, 65.0],
    })
    raw_tic_df.to_parquet(cache_file, index=False)

    known_toi_df = pd.DataFrame({"tic_id": ["111"]})
    known_conf_df = pd.DataFrame({"tic_id": ["333"]})

    def _fake_read_silver(table_name: str, silver_bucket: str | None = None) -> pd.DataFrame:
        if table_name == "tess_candidates":
            return known_toi_df
        return known_conf_df

    with patch("src.ctoi_discovery.read_latest_silver_parquet", side_effect=_fake_read_silver):
        unalerted = query_unalerted_nearby_tics(limit=10)

    assert list(unalerted["tic_id"]) == ["222"]
    assert "st_tmag" in unalerted.columns
    assert "sy_dist" in unalerted.columns


def test_check_odd_even_transit_consistency_and_plot(tmp_path) -> None:
    t, y = _make_synthetic_transit_lc(
        period_days=10.0,
        t0_days=2.5,
        duration_hours=2.4,
        depth_ppm=3000.0,
        baseline_days=80.0,
    )

    fake_stitched = MagicMock()
    fake_stitched.time.value = t
    fake_stitched.flux.value = y
    fake_stitched.remove_nans.return_value = fake_stitched
    fake_stitched.remove_outliers.return_value = fake_stitched
    fake_stitched.bin.return_value = fake_stitched

    fake_collection = MagicMock()
    fake_collection.__len__.return_value = 3
    fake_collection.stitch.return_value = fake_stitched

    fake_search = MagicMock()
    fake_search.__len__.return_value = 3
    fake_search.author = np.array(["SPOC", "SPOC", "SPOC"])
    fake_search.__getitem__.return_value = fake_search
    fake_search.download_all.return_value = fake_collection


    plot_dir = tmp_path / "plots"
    with patch("src.ctoi_discovery.lk.search_lightcurve", return_value=fake_search):
        ratio = check_odd_even_transit_consistency(
            tic_id="987654321",
            period_days=10.0,
            duration_hours=2.4,
            t0_days=2.5,
            plot_dir=plot_dir,
            cache_dir=tmp_path,
        )

    assert ratio is not None
    assert ratio >= 0.85
    assert (plot_dir / "TIC_987654321_folded.png").exists()


def test_run_blind_ctoi_sweep_flags_valid_and_rejects_eb(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)    
    monkeypatch.delenv("GOLD_BUCKET_NAME", raising=False)

    targets_df = pd.DataFrame({
        "tic_id": ["501", "502"],
        "st_tmag": [12.8, 13.0],
        "st_teff": [3600.0, 3550.0],
        "st_rad": [0.45, 0.50],
        "sy_dist": [50.0, 60.0],
    })

    def _fake_scan(tic_id: str, catalog_period=None, max_sectors: int = 3, return_lightcurve: bool = False):
        if tic_id == "501":
            # Valid planetary transit (2,500 ppm)
            return {
                "tic_id": "501",
                "sectors_analyzed": 3,
                "period_match_catalog": None,
                "period_harmonic_multiple": None,
                "bls_status": "ok",
                "bls_period_days": 11.2,
                "bls_t0": 1500.5,
                "bls_duration_hours": 2.2,
                "bls_depth_ppm": 2500.0,
                "bls_sde": 11.4,
                "bls_verified": True,
            }
        # Deep eclipsing binary false positive (45,000 ppm > 10,000 ppm ceiling)
        return {
            "tic_id": "502",
            "sectors_analyzed": 2,
            "period_match_catalog": None,
            "period_harmonic_multiple": None,
            "bls_status": "ok",
            "bls_period_days": 4.5,
            "bls_t0": 1501.0,
            "bls_duration_hours": 3.0,
            "bls_depth_ppm": 45000.0,
            "bls_sde": 18.2,
            "bls_verified": True,
        }

    with (
        patch("src.ctoi_discovery.query_unalerted_nearby_tics", return_value=targets_df),
        patch("src.ctoi_discovery.scan_tic_lightcurve", side_effect=_fake_scan),
        patch("src.ctoi_discovery.check_odd_even_transit_consistency", return_value=0.92),
    ):
        csv_path = run_blind_ctoi_sweep(limit=2)

    out_df = pd.read_csv(csv_path)
    row_501 = out_df[out_df["tic_id"] == 501].iloc[0]
    row_502 = out_df[out_df["tic_id"] == 502].iloc[0]

    assert bool(row_501["is_ctoi_candidate"]) is True
    assert row_501["est_pl_rade"] == 2.45
    assert bool(row_502["is_ctoi_candidate"]) is False
    
def test_query_unalerted_nearby_tics_skip_scanned(tmp_path, monkeypatch) -> None:
    """Verify skip_scanned=True excludes TIC IDs already saved in prior ctoi_discoveries.csv files."""
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / "data" / "bronze" / "tic_pool_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "tic_d100_teff3900_tmag12.5_14.5.parquet"

    pd.DataFrame({
        "tic_id": ["111", "222", "333"],
        "Tmag": [12.6, 12.7, 12.8],
        "Teff": [3500.0, 3600.0, 3700.0],
        "rad": [0.45, 0.50, 0.40],
        "d": [45.0, 55.0, 65.0],
    }).to_parquet(cache_file, index=False)

    prev_gold = tmp_path / "data" / "gold" / "ingest_date=2026-12-10"
    prev_gold.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tic_id": ["111", "222"]}).to_csv(prev_gold / "ctoi_discoveries.csv", index=False)

    with patch("src.ctoi_discovery.read_latest_silver_parquet", side_effect=FileNotFoundError):
        unalerted = query_unalerted_nearby_tics(limit=10, skip_scanned=True)

    assert list(unalerted["tic_id"]) == ["333"]


# ---------------------------------------------------------------------------
# Offline unit tests for src/ctoi_vetter.py
# ---------------------------------------------------------------------------

from src.ctoi_vetter import (
    SectorData,
    build_dossier,
    contamination_from_table,
    exofop_check,
    upsert_results_csv,
    vet_candidate,
    write_outputs,
)


def _make_synthetic_sector(
    sector: int,
    t_start: float,
    period: float,
    t0: float,
    depth: float = 0.006,
    duration_hr: float = 2.5,
    span_days: float = 27.0,
    cadence_min: float = 10.0,
    inject_transits: bool = True,
    centroid_shift_px: float = 0.0,
    edge_ramp_depth: float = 0.0,
    seed: int = 42,
) -> SectorData:
    """Build a realistic two-orbit TESS sector with optional transits, edge ramps, and centroid shifts."""
    rng = np.random.default_rng(seed + sector)
    dt = cadence_min / 1440.0
    # Split into two ~13-day orbits separated by a 1.2-day downlink gap
    orbit1 = np.arange(t_start, t_start + 12.9, dt)
    orbit2 = np.arange(t_start + 14.1, t_start + span_days, dt)
    time = np.concatenate([orbit1, orbit2])

    flux = 1.0 + rng.normal(0.0, 0.0004, size=time.size)
    flux_err = np.full(time.size, 0.0004)
    centr1 = 500.0 + rng.normal(0.0, 0.005, size=time.size)
    centr2 = 500.0 + rng.normal(0.0, 0.005, size=time.size)

    dur_days = duration_hr / 24.0
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) <= 0.5 * dur_days

    if inject_transits:
        flux[in_transit] -= depth
        if centroid_shift_px != 0.0:
            centr1[in_transit] += centroid_shift_px

    if edge_ramp_depth > 0.0:
        # Inject sharp artificial dips in the first 0.5 days of each orbit (momentum-dump artifact)
        for orb in (orbit1, orbit2):
            edge_mask = (time >= orb[0]) & (time <= orb[0] + 0.5)
            flux[edge_mask] -= edge_ramp_depth

    return SectorData(
        sector=sector,
        author="SPOC",
        time=time,
        flux=flux,
        flux_err=flux_err,
        centr1=centr1,
        centr2=centr2,
    )


def test_ctoi_vetter_clean_candidate_passes(tmp_path):
    """A genuine multi-sector transit with stable centroids and unclaimed period should PASS and write outputs."""
    period = 3.25
    t0 = 2802.10
    sectors = [
        _make_synthetic_sector(10, 2800.0, period, t0),
        _make_synthetic_sector(11, 2830.0, period, t0),
        _make_synthetic_sector(12, 2860.0, period, t0),
    ]
    exofop_df = pd.DataFrame({"TIC ID": [999999,], "CTOI": ["999999.01"], "Period (days)": [5.12]})



    outcome = vet_candidate(
        tic_id=320536559,
        period=period,
        t0=t0,
        sectors=sectors,
        exofop_table=exofop_df,
        skip_contamination=True,
        extras={"est_pl_rade": 1.35, "Tmag": 13.4},
    )

    assert outcome.checks["epoch_consistency"].status == "pass"
    assert outcome.checks["out_of_sample"].status == "pass"
    assert outcome.checks["centroid"].status == "pass"
    assert outcome.checks["exofop_ctoi"].status == "pass"
    assert outcome.verdict == "REVIEW"  # contamination skipped -> review

    # Force all checks to pass and verify dossier + CSV deduplication
    outcome.checks["contamination"] = outcome.checks["exofop_ctoi"]
    outcome.verdict = "PASS"
    written = write_outputs(outcome, {"est_pl_rade": 1.35}, tmp_path, make_plots=False)

    csv_path = tmp_path / "ctoi_vetted_results.csv"
    dossier_path = tmp_path / "ctoi_dossier_TIC320536559.md"
    assert csv_path in written and csv_path.exists()
    assert dossier_path in written and dossier_path.exists()

    dossier_text = build_dossier(outcome, {"est_pl_rade": 1.35})
    assert "2457000.0" in dossier_text
    assert "TIC 320536559" in dossier_text

    # Re-upserting the same candidate must not create duplicate rows
    upsert_results_csv(csv_path, outcome.row)
    df_out = pd.read_csv(csv_path)
    assert len(df_out) == 1


def test_ctoi_vetter_rejects_clean_sector_dropout():
    """A signal present in early sectors that vanishes in a clean later sector must FAIL."""
    period = 4.10
    t0 = 2803.00
    sectors = [
        _make_synthetic_sector(20, 2800.0, period, t0, inject_transits=True),
        _make_synthetic_sector(21, 2830.0, period, t0, inject_transits=True),
        _make_synthetic_sector(88, 2860.0, period, t0, inject_transits=False),
    ]

    outcome = vet_candidate(
        tic_id=320536559,
        period=period,
        t0=t0,
        sectors=sectors,
        skip_exofop=True,
        skip_contamination=True,
    )

    assert outcome.checks["epoch_consistency"].status == "fail"
    assert "88" in outcome.checks["epoch_consistency"].metrics["dropout_sectors"]
    assert outcome.checks["out_of_sample"].status == "fail"
    assert outcome.verdict == "FAIL"


def test_ctoi_vetter_trims_orbit_edge_momentum_dumps():
    """Artificial dips confined to the 1.5-day orbit edges must be trimmed away."""
    period = 13.70
    t0 = 2800.20  # Falls right inside the orbit-start momentum-dump window
    sectors = [
        _make_synthetic_sector(30, 2800.0, period, t0, inject_transits=False, edge_ramp_depth=0.02),
        _make_synthetic_sector(31, 2827.4, period, t0, inject_transits=False, edge_ramp_depth=0.02),
    ]

    outcome = vet_candidate(
        tic_id=111222333,
        period=period,
        t0=t0,
        sectors=sectors,
        duration_hours=2.5,
        refine=False,
        skip_exofop=True,
        skip_contamination=True,
    )

    assert outcome.checks["epoch_consistency"].metrics["n_epochs_dip"] == 0
    assert outcome.verdict != "PASS"



def test_ctoi_vetter_flags_background_eclipsing_binary_centroid_shift():
    """An in-transit centroid shift > 2.0 arcsec (~0.10 TESS pixels) must FAIL centroid_check."""
    period = 2.80
    t0 = 2802.00
    # 0.25 pixels * 21 arcsec/pixel = 5.25 arcsec shift (> 2.0 arcsec limit)
    sectors = [
        _make_synthetic_sector(40, 2800.0, period, t0, centroid_shift_px=0.25),
        _make_synthetic_sector(41, 2830.0, period, t0, centroid_shift_px=0.25),
    ]

    outcome = vet_candidate(
        tic_id=444555666,
        period=period,
        t0=t0,
        sectors=sectors,
        skip_exofop=True,
        skip_contamination=True,
    )

    assert outcome.checks["centroid"].status == "fail"
    assert outcome.checks["centroid"].metrics["centroid_shift_arcsec"] > 2.0
    assert outcome.verdict == "FAIL"


@pytest.mark.parametrize("claimed_period", [3.50, 7.00, 1.75])
def test_ctoi_vetter_exofop_collision_and_harmonic_aliases(claimed_period):
    """ExoFOP check must FAIL if the exact period or a 2x/0.5x alias is already claimed."""
    exofop_df = pd.DataFrame(
        {
            "TIC ID": [777888999,],
            "CTOI": ["777888999.01"],
            "Period (days)": [claimed_period],
        }
    )
    res = exofop_check(exofop_df, tic_id=777888999, period=3.50)
    assert res.status == "fail"
    assert "already claimed" in res.detail


def test_ctoi_vetter_contamination_from_table():
    """Bright neighbors within 42 arcsec (2 TESS pixels) trigger REVIEW; distant ones PASS."""
    clean_neighbors = pd.DataFrame(
        {
            "ID": [100, 101, 102],
            "Tmag": [13.0, 17.5, 11.0],
            "dstArcSec": [0.0, 20.0, 55.0],  # 102 is outside 42 arcsec radius
        }
    )
    assert contamination_from_table(clean_neighbors, tic_id=100, tmag_target=13.0).status == "pass"

    crowded_neighbors = pd.DataFrame(
        {
            "ID": [100, 101],
            "Tmag": [13.0, 13.5],  # Flux ratio ~0.63 >= 0.30 threshold
            "dstArcSec": [0.0, 18.0],
        }
    )
    assert contamination_from_table(crowded_neighbors, tic_id=100, tmag_target=13.0).status == "review"

def test_ctoi_vetter_rejects_unphysical_duty_cycle_starspot():
    """A 6-hour dip on a 1.3-day period (19.2% duty cycle) must FAIL duty_cycle check."""
    period = 1.303552
    t0 = 2801.0
    sectors = [
        _make_synthetic_sector(50, 2800.0, period, t0, duration_hr=6.0),
        _make_synthetic_sector(51, 2830.0, period, t0, duration_hr=6.0),
    ]

    outcome = vet_candidate(
        tic_id=192798755,
        period=period,
        t0=t0,
        sectors=sectors,
        skip_exofop=True,
        skip_contamination=True,
        extras={"st_rad": 0.20},
    )

    assert outcome.checks["duty_cycle"].status == "fail"
    assert outcome.verdict == "FAIL"

def test_write_outputs_skips_plots_on_fail_verdict(tmp_path):
    """Verify write_outputs skips plot generation for FAIL verdicts and saves plots for REVIEW/PASS."""
    period = 3.25
    t0 = 2802.10
    sectors = [
        _make_synthetic_sector(10, 2800.0, period, t0),
        _make_synthetic_sector(11, 2830.0, period, t0),
    ]
    outcome = vet_candidate(
        tic_id=555666777,
        period=period,
        t0=t0,
        sectors=sectors,
        skip_exofop=True,
        skip_contamination=True,
    )

    with (
        patch("src.ctoi_vetter.plot_sector_overview", side_effect=lambda *a: a[-1]) as mock_sec_plot,
        patch("src.ctoi_vetter.plot_transit_grid", side_effect=lambda *a: a[-1]) as mock_tr_plot,
    ):
        outcome.verdict = "FAIL"
        written_fail = write_outputs(outcome, {}, tmp_path, make_plots=True)
        assert not any(p.suffix == ".png" for p in written_fail)
        assert mock_sec_plot.call_count == 0
        assert mock_tr_plot.call_count == 0

        outcome.verdict = "REVIEW"
        written_review = write_outputs(outcome, {}, tmp_path, make_plots=True)
        assert sum(p.suffix == ".png" for p in written_review) == 2
        assert mock_sec_plot.call_count == 1
        assert mock_tr_plot.call_count == 1

from src.ctoi_tracker import update_ctoi_ledger


def test_ctoi_tracker_aggregates_and_deduplicates(tmp_path, monkeypatch):
    """Verify global CTOI funnel counts deduplicate across dates and tally PASS/REVIEW/FAIL."""
    monkeypatch.delenv("GOLD_BUCKET_NAME", raising=False)
    gold_root = tmp_path / "data" / "gold"

    # Day 1 discovery: 3 stars scanned, 2 flagged as candidates
    day1 = gold_root / "ingest_date=2026-12-14"
    day1.mkdir(parents=True)
    pd.DataFrame(
        {
            "tic_id": ["1001", "1002", "1003"],
            "is_ctoi_candidate": [True, True, False],
        }
    ).to_csv(day1 / "ctoi_discoveries.csv", index=False)

    # Day 1 vetting: 1001 -> PASS, 1002 -> FAIL
    pd.DataFrame(
        {
            "tic_id": ["1001", "1002"],
            "verdict": ["PASS", "FAIL"],
        }
    ).to_csv(day1 / "ctoi_vetted_results.csv", index=False)

    # Day 2 discovery: 2 new stars scanned (1004 flagged, 1005 rejected) + 1 duplicate (1003)
    day2 = gold_root / "ingest_date=2026-12-15"
    day2.mkdir(parents=True)
    pd.DataFrame(
        {
            "tic_id": ["1003", "1004", "1005"],
            "is_ctoi_candidate": [False, True, False],
        }
    ).to_csv(day2 / "ctoi_discoveries.csv", index=False)

    # Day 2 vetting: 1001 re-vetted and updated to FAIL (starspot), 1004 -> REVIEW
    pd.DataFrame(
        {
            "tic_id": ["1001", "1004"],
            "verdict": ["FAIL", "REVIEW"],
        }
    ).to_csv(day2 / "ctoi_vetted_results.csv", index=False)

    csv_out = tmp_path / "data" / "ctoi_lifetime_funnel.csv"
    md_out = tmp_path / "data" / "CTOI_FUNNEL.md"
    stats = update_ctoi_ledger(gold_root=gold_root, csv_path=csv_out, md_path=md_out)

    assert stats["total_scanned"] == 5
    assert stats["flagged_candidates"] == 3
    assert stats["total_vetted"] == 3
    assert stats["vetted_pass"] == 0
    assert stats["vetted_review"] == 1
    assert stats["vetted_fail"] == 2
    assert stats["pending_vetting"] == 0
    assert csv_out.exists()
    assert md_out.exists()
    assert "TESS-Lakehouse Global CTOI Discovery & Vetting Funnel" in md_out.read_text(encoding="utf-8")

from src.ctoi_vetter import build_targets, parse_args


def test_ctoi_vetter_skips_previously_vetted_unless_revet_all(tmp_path, monkeypatch):
    """Verify build_targets skips already-vetted TICs by default and includes them with --revet-all."""
    monkeypatch.chdir(tmp_path)
    gold_root = tmp_path / "data" / "gold"
    day1 = gold_root / "ingest_date=2026-12-14"
    day1.mkdir(parents=True)

    disc_csv = day1 / "ctoi_discoveries.csv"
    pd.DataFrame(
        {
            "tic_id": ["101", "102"],
            "bls_period_days": [3.5, 5.2],
            "bls_t0": [2800.1, 2801.4],
            "is_ctoi_candidate": [True, True],
        }
    ).to_csv(disc_csv, index=False)

    # Mark TIC 101 as already vetted
    pd.DataFrame({"tic_id": ["101"], "verdict": ["FAIL"]}).to_csv(
        day1 / "ctoi_vetted_results.csv", index=False
    )

    monkeypatch.setattr("src.ctoi_vetter.GOLD_DIR", gold_root)
    monkeypatch.setattr("src.ctoi_vetter.find_latest_discoveries_csv", lambda: disc_csv)
    monkeypatch.setattr(
        "src.ctoi_vetter.load_previously_vetted_tics",
        lambda: set(pd.read_csv(day1 / "ctoi_vetted_results.csv")["tic_id"].astype(int)),
    )

    # Default run skips TIC 101 and keeps only TIC 102
    targets_default = build_targets(parse_args([]))
    assert [t.tic_id for t in targets_default] == [102,]

    # --revet-all restores both TIC 101 and TIC 102
    targets_revet = build_targets(parse_args(["--revet-all"]))
    assert [t.tic_id for t in targets_revet] == [101, 102]


def test_ctoi_vetter_rejects_odd_even_eb_and_single_epoch_spike():
    """Verify odd/even depth mismatch and single-epoch SNR dominance are flagged."""
    period = 3.0
    t0 = 2801.5
    s1 = _make_synthetic_sector(60, 2800.0, period, t0, depth=0.008)
    # Halve depth on even epochs to simulate a 2xP eclipsing binary
    dur_days = 2.5 / 24.0
    for idx in range(-2, 15):
        if idx % 2 == 0:
            tc = t0 + idx * period
            mask = np.abs(s1.time - tc) <= 0.5 * dur_days
            s1.flux[mask] += 0.004

    outcome = vet_candidate(
        tic_id=999111222,
        period=period,
        t0=t0,
        sectors=[s1],
        refine=False,
        skip_exofop=True,
        skip_contamination=True,
    )
    assert outcome.checks["odd_even"].status == "fail"
    assert outcome.verdict == "FAIL"

def test_ctoi_vetter_fails_when_zero_clean_transit_windows_observed():
    """When all predicted transits fall in downlink gaps or trimmed edges (0 observed), verdict must FAIL."""
    period = 40.0
    t0 = 2813.5  # Falls directly inside the mid-sector downlink gap (2812.9 to 2814.1)
    s1 = _make_synthetic_sector(70, 2800.0, period, t0, inject_transits=False)

    outcome = vet_candidate(
        tic_id=269615737,
        period=period,
        t0=t0,
        sectors=[s1],
        refine=False,
        skip_exofop=True,
        skip_contamination=True,
    )
    assert outcome.checks["epoch_consistency"].status == "fail"
    assert outcome.verdict == "FAIL"


from src import ctoi_vetter as vet


def test_mask_flares_strips_flare_tail_but_keeps_transit():
    rng = np.random.default_rng(42)
    cadence = 10.0 / 1440.0  # 10-minute cadence
    time = np.arange(1450.0, 1462.0, cadence)
    flux = 1.0 + rng.normal(0.0, 0.0005, size=time.size)

    # Inject a genuine 4000 ppm box transit around t = 1453.0
    transit_mask = np.abs(time - 1453.0) <= 0.04
    flux[transit_mask] -= 0.004

    # Inject an impulsive stellar flare + exponential decay tail around t = 1458.4
    flare_idx = int(np.argmin(np.abs(time - 1458.4)))
    flux[flare_idx] += 0.025
    flux[flare_idx + 1] += 0.014
    flux[flare_idx + 2] += 0.007

    sd = vet.SectorData(
        sector=5,
        author="SPOC",
        time=time,
        flux=flux,
        flux_err=np.full_like(flux, 0.0005),
    )
    cleaned = vet.mask_flares(sd)
    removed = np.setdiff1d(time, cleaned.time)
    
    if not np.any(
        np.isclose(
            removed,
            time[flare_idx],
            atol=1e-6,
            rtol=0
        )
    ):
        pytest.fail(
            f"n_removed={removed.size}, removed={removed[:10]}, "
            f"flare_t={time[flare_idx]}, "
            f"flux_peak={sd.flux[flare_idx]:.6f}"
        )


    
    # Flare peak and immediate decay cadences should be masked out
    for offset in (0, 1, 2):
        assert not np.any(
            np.isclose(
                cleaned.time,
                time[flare_idx + offset],
                atol=1e-6,
                rtol=0
            )
        )


    # All genuine transit cadences must remain intact
    assert np.sum(np.abs(cleaned.time - 1453.0) <= 0.04) == np.sum(transit_mask)



def test_odd_even_and_secondary_check_edge_cases():
    rng = np.random.default_rng(7)
    time = np.arange(1450.0, 1463.0, 10.0 / 1440.0)
    flux = 1.0 + rng.normal(0.0, 0.0004, size=time.size)
    sd = vet.SectorData(5, "SPOC", time, flux, np.full_like(flux, 0.0004))
    ephem = vet.Ephemeris(period=5.0, t0=1451.0, duration=2.0 / 24.0, depth=0.003)

    # 1. Single-epoch detection (1 odd, 0 even) -> REVIEW with NaN ratio
    single_odd = [vet.EpochResult(5, 1, 1456.0, 12, 12, 3000.0, 8.5, "dip")]
    res_single = vet.odd_even_and_secondary_check([sd], single_odd, ephem)
    assert res_single.status == "review"
    assert "insufficient odd/even epochs" in res_single.detail
    assert np.isnan(res_single.metrics["odd_even_ratio"])

    # 2. Odd/even depth mismatch across multiple epochs -> FAIL (2xP eclipsing binary)
    eb_epochs = [
        vet.EpochResult(5, 1, 1451.0, 12, 12, 4000.0, 10.0, "dip"),
        vet.EpochResult(5, 2, 1456.0, 12, 12, 1500.0, 4.0, "dip"),
        vet.EpochResult(5, 3, 1461.0, 12, 12, 4100.0, 10.2, "dip"),
        vet.EpochResult(5, 4, 1466.0, 12, 12, 1400.0, 3.8, "dip"),
    ]
    res_eb = vet.odd_even_and_secondary_check([sd], eb_epochs, ephem)
    assert res_eb.status == "fail"
    assert "odd/even depth mismatch" in res_eb.detail

    # 3. Single-epoch target with a deep secondary eclipse at phase 0.5 -> FAIL
    flux_sec = flux.copy()
    phase = ((time - ephem.t0) % ephem.period) / ephem.period
    sec_mask = np.abs(phase - 0.5) * ephem.period <= 0.5 * ephem.duration
    flux_sec[sec_mask] -= 0.005
    sd_sec = vet.SectorData(5, "SPOC", time, flux_sec, np.full_like(flux_sec, 0.0004))
    res_sec = vet.odd_even_and_secondary_check([sd_sec], single_odd, ephem)
    assert res_sec.status == "fail"
    assert "secondary eclipse" in res_sec.detail


def test_main_summary_filters_fails_and_counts_vetted(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(vet, "GOLD_DIR", tmp_path)

    targets = [
        vet.Target(100001, 5.0, 1451.0, {}),
        vet.Target(100002, 6.0, 1452.0, {}),
        vet.Target(100003, 7.0, 1453.0, {}),
    ]
    monkeypatch.setattr(vet, "build_targets", lambda args: targets)

    verdict_map = {100001: "FAIL", 100002: "REVIEW", 100003: "PASS"}

    def fake_vet_candidate(tic_id, period, t0, **kwargs):
        v = verdict_map[tic_id]
        ephem = vet.Ephemeris(period=period, t0=t0, duration=0.1, depth=0.002)
        row = {
            "tic_id": tic_id,
            "input_period": period,
            "verdict": v,
            "vetted_on": "2026-12-15",
            "refined_period": period,
            "refined_t0_btjd": t0,
            "refined_t0_bjd": t0 + vet.BTJD_OFFSET,
            "duration_hr": 2.4,
            "depth_ppm": 2000.0,
            "stacked_snr": 10.0,
            "n_sectors": 1,
            "sectors": "5",
        }
        return vet.VettingOutcome(row, ephem, [], [], {"check": vet.CheckResult(v.lower(), "ok")}, v)

    monkeypatch.setattr(vet, "vet_candidate", fake_vet_candidate)

    import src.ctoi_tracker as tracker

    monkeypatch.setattr(
        tracker,
        "update_ctoi_ledger",
        lambda: {
            "total_scanned": 500,
            "flagged_candidates": 115,
            "total_vetted": 115,
            "vetted_pass": 1,
            "vetted_review": 4,
            "vetted_fail": 110,
            "pending_vetting": 0,
        },
    )

    rc = vet.main(["--skip-exofop", "--skip-contamination", "--no-plots"])
    assert rc == 0

    out = capsys.readouterr().out
    assert "Summary (3 vetted this run \u2014 PASS: 1, REVIEW: 1, FAIL: 1):" in out
    assert "TIC 100002: REVIEW" in out
    assert "TIC 100003: PASS" in out
    assert "TIC 100001: FAIL" not in out


def test_ctoi_discovery_mask_flares_strips_flares_and_preserves_transits() -> None:
    from src.ctoi_discovery import mask_flares

    rng = np.random.default_rng(123)
    cadence = 10.0 / 1440.0  # 10-minute cadence
    # Two sectors separated by a >1.0-day gap to test orbit/sector gap splitting
    sec1 = np.arange(1450.0, 1462.0, cadence)
    sec2 = np.arange(1465.0, 1477.0, cadence)
    time_days = np.concatenate([sec1, sec2])
    flux = 1.0 + rng.normal(0.0, 0.0004, size=time_days.size)

    # Inject genuine 3,500 ppm planetary transits in both sectors
    t1_mask = np.abs(time_days - 1454.0) <= 0.04
    t2_mask = np.abs(time_days - 1469.0) <= 0.04
    flux[t1_mask] -= 0.0035
    flux[t2_mask] -= 0.0035

    # Inject a strong stellar flare + decay tail in Sector 1
    flare_idx = int(np.argmin(np.abs(time_days - 1458.5)))
    flux[flare_idx] += 0.030
    flux[flare_idx + 1] += 0.016
    flux[flare_idx + 2] += 0.008

    t_clean, f_clean = mask_flares(time_days, flux)

    assert t_clean.size == f_clean.size
    # Flare peak and decay cadences must be removed
    for offset in (0, 1, 2):
        assert not np.any(np.isclose(t_clean, time_days[flare_idx + offset], atol=1e-6, rtol=0))

    # All genuine transit cadences in both sectors must be preserved
    assert np.sum(np.abs(t_clean - 1454.0) <= 0.04) == np.sum(t1_mask)
    assert np.sum(np.abs(t_clean - 1469.0) <= 0.04) == np.sum(t2_mask)

from src.bedrock_analyst import (
    SQLValidationError,
    ask_lakehouse,
    validate_athena_sql,
)


def test_validate_athena_sql_enforces_read_only_and_limit():
    """Verify SQL guardrail allows valid SELECT/WITH, auto-adds LIMIT, and blocks DDL/DML."""
    sql = validate_athena_sql("```sql\nSELECT toi, tic_id FROM tess_lakehouse_db.tess_candidates;\n```")
    assert sql.startswith("SELECT toi, tic_id")
    assert sql.endswith("LIMIT 25")

    with pytest.raises(SQLValidationError):
        validate_athena_sql("DROP TABLE tess_lakehouse_db.tess_candidates")

    with pytest.raises(SQLValidationError):
        validate_athena_sql("SELECT * FROM tess_lakehouse_db.tess_candidates; DELETE FROM tess_candidates")

    with pytest.raises(SQLValidationError):
        validate_athena_sql("SELECT * FROM secret_other_db.users")


def test_ask_lakehouse_nl_to_sql_offline_roundtrip(tmp_path, monkeypatch):
    """Test end-to-end NL-to-SQL generation and execution against local Silver Parquet."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENABLE_BEDROCK", "false")
    monkeypatch.setenv("USE_LOCAL_OLLAMA", "false")
    monkeypatch.setenv("EXECUTE_ATHENA", "false")
    monkeypatch.delenv("SILVER_BUCKET_NAME", raising=False)
    monkeypatch.delenv("GOLD_BUCKET_NAME", raising=False)

    silver_dir = tmp_path / "data/silver/tess_candidates/ingest_date=2026-12-16"
    silver_dir.mkdir(parents=True)
    df = clean_dataset(
        pd.DataFrame(
            [
                {
                    "toi": "700.01",
                    "tic_id": "150428135",
                    "tfopwg_disp": "PC",
                    "pl_rade": 1.04,
                    "pl_orbper": 37.4,
                    "pl_insol": 0.87,
                    "st_teff": 3480.0,
                    "st_rad": 0.42,
                    "sy_dist": 31.1,
                },
                {
                    "toi": "999.01",
                    "tic_id": "999999999",
                    "tfopwg_disp": "PC",
                    "pl_rade": 1.20,
                    "pl_orbper": 25.0,
                    "pl_insol": 0.95,
                    "st_teff": 3600.0,
                    "st_rad": 0.45,
                    "sy_dist": 85.0,
                },
            ]
        ),
        "tess_candidates",
    )
    df.to_parquet(silver_dir / "tess_candidates.parquet", index=False)

    sql, result_df, summary = ask_lakehouse(
        "Which unconfirmed rocky habitable zone candidates are within 40 parsecs?"
    )
    assert "tess_lakehouse_db.tess_candidates" in sql
    assert "sy_dist <= 40.0" in sql
    assert list(result_df["toi"]) == ["700.01"]
    assert "**1** matching row" in summary



def test_lambda_handler_runs_ingestion_and_transformation(monkeypatch):
    """Verify lambda_handler orchestrates ingestion -> transformation and returns 200 JSON."""
    monkeypatch.setenv("BRONZE_BUCKET_NAME", "tess-bronze-test")
    monkeypatch.setenv("SILVER_BUCKET_NAME", "tess-silver-test")

    call_order: list[str] = []

    def fake_ingest(bronze_bucket: str | None = None) -> dict[str, str]:
        call_order.append(f"ingest:{bronze_bucket}")
        return {"confirmed_planets": "s3://tess-bronze-test/confirmed_planets/test.csv"}

    def fake_transform(
        bronze_bucket: str | None = None,
        silver_bucket: str | None = None,
    ) -> dict[str, str]:
        call_order.append(f"transform:{bronze_bucket}->{silver_bucket}")
        return {"confirmed_planets": "s3://tess-silver-test/confirmed_planets/test.parquet"}

    monkeypatch.setattr("src.lambda_handler.run_ingestion", fake_ingest)
    monkeypatch.setattr("src.lambda_handler.run_transformation", fake_transform)

    response = lambda_handler({"source": "aws.events"}, None)
    assert response["statusCode"] == 200
    assert call_order == [
        "ingest:tess-bronze-test",
        "transform:tess-bronze-test->tess-silver-test",
    ]

    body = json.loads(response["body"])
    assert body["status"] == "success"
    assert body["bronze_bucket"] == "tess-bronze-test"
    assert body["silver_bucket"] == "tess-silver-test"
    assert "confirmed_planets" in body["ingested_files"]
    assert "confirmed_planets" in body["transformed_files"]


def test_lambda_handler_requires_s3_bucket_env_vars(monkeypatch):
    """Verify lambda_handler fails fast when S3 bucket environment variables are unset."""
    monkeypatch.delenv("BRONZE_BUCKET_NAME", raising=False)
    monkeypatch.delenv("SILVER_BUCKET_NAME", raising=False)

    with pytest.raises(ValueError, match="BRONZE_BUCKET_NAME"):
        lambda_handler({}, None)

def test_tesscut_to_lc_subtracts_background_detrends_and_attaches_centroids():
    """Verify _tesscut_to_lc removes scattered-light ramps, preserves transit dips, and aligns centroids."""
    import lightkurve as lk
    import numpy as np

    from src.ctoi_vetter import _lc_to_sector_data, _tesscut_to_lc

    rng = np.random.default_rng(42)
    n_cadences = 120
    ny, nx = 11, 11
    time = np.linspace(3000.0, 3010.0, n_cadences)

    # Synthetic scattered-light ramp across all pixels + Gaussian noise
    ramp = 150.0 * np.sin(np.linspace(0, 1.5 * np.pi, n_cadences)) + 300.0
    cube = rng.normal(loc=0.0, scale=1.5, size=(n_cadences, ny, nx)) + ramp[:, None, None]

    # Add central target star (3x3 core around pixel (5, 5)) with a 1% transit dip
    star_flux = np.full(n_cadences, 2000.0)
    in_transit = (np.abs(time - 3003.0) < 0.15) | (np.abs(time - 3007.0) < 0.15)
    star_flux[in_transit] *= 0.99
    cube[:, 4:7, 4:7] += star_flux[:, None, None]

    # Inject one NaN cadence to verify centroid array length alignment after remove_nans()
    cube[10, :, :] = np.nan

    class _FakeFlux:
        def __init__(self, arr: np.ndarray):
            self.value = arr

    class _FakeTPF:
        def __init__(self, t: np.ndarray, data: np.ndarray):
            self.time = t
            self.flux = _FakeFlux(data)
            self.shape = data.shape

        def create_threshold_mask(self, threshold: float = 3.0, reference_pixel=None) -> np.ndarray:
            mask = np.zeros((ny, nx), dtype=bool)
            if reference_pixel == "center" or threshold >= 2.0:
                mask[4:7, 4:7] = True
            else:
                mask[3:8, 3:8] = True
            return mask

        def to_lightcurve(self, aperture_mask: np.ndarray) -> lk.LightCurve:
            ap_sum = np.sum(self.flux.value[:, aperture_mask], axis=1)
            return lk.LightCurve(time=self.time, flux=ap_sum, flux_err=np.full(n_cadences, 5.0))

        def estimate_centroids(self, aperture_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            col = np.full(n_cadences, 5.02) + rng.normal(0.0, 0.002, size=n_cadences)
            row = np.full(n_cadences, 4.98) + rng.normal(0.0, 0.002, size=n_cadences)
            return col, row

    fake_tpf = _FakeTPF(time, cube)
    lc = _tesscut_to_lc(fake_tpf)

    # NaN cadence should be dropped and centroids must match remaining 119 cadences
    assert len(lc) == n_cadences - 1
    assert "mom_centr1" in lc.columns
    assert "mom_centr2" in lc.columns
    assert len(lc["mom_centr1"]) == len(lc)
    assert len(lc["mom_centr2"]) == len(lc)

    # Convert to SectorData and confirm scattered-light ramp is flattened while transit dips remain
    sd = _lc_to_sector_data(lc, sector=75, author="TESScut")
    assert sd.author == "TESScut"
    assert sd.centr1 is not None and sd.centr2 is not None
    assert np.isclose(np.median(sd.centr1), 5.02, atol=0.02)
    assert np.isclose(np.median(sd.centr2), 4.98, atol=0.02)

    valid_transit = in_transit[np.arange(n_cadences) != 10]
    oot_flux = sd.flux[~valid_transit]
    intr_flux = sd.flux[valid_transit]
    assert np.std(oot_flux) < 0.003  # Ramp removed cleanly
    assert (np.median(oot_flux) - np.median(intr_flux)) > 0.006  # ~1% transit preserved

def test_download_sectors_falls_back_to_tesscut_when_hlsp_empty(monkeypatch, tmp_path):
    """Verify download_sectors queries lk.search_tesscut when SPOC/TESS-SPOC/QLP return no rows."""
    import lightkurve as lk
    import numpy as np
    from astropy.table import Table

    import src.ctoi_vetter as vetter

    monkeypatch.setattr(vetter, "MAST_CACHE_DIR", tmp_path / "mast_cache")

    searched_authors: list[str] = []

    def _empty_search_lightcurve(target, mission="TESS", author=None):
        searched_authors.append(author)
        return lk.SearchResult(Table(names=["sequence_number", "exptime"], dtype=[int, float]))

    class _FakeCutoutRow:
        def download(self, cutout_size=11, download_dir=None):
            assert cutout_size == 11
            n_pts = 80
            t = np.linspace(3100.0, 3110.0, n_pts)
            lc = lk.LightCurve(time=t, flux=np.ones(n_pts), flux_err=np.full(n_pts, 1e-4))
            lc["mom_centr1"] = np.full(n_pts, 5.0)
            lc["mom_centr2"] = np.full(n_pts, 5.0)
            return lc

    class _FakeCutoutSearchResult:
        def __init__(self):
            self.table = Table({"sequence_number": [72]})

        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return _FakeCutoutRow()

    tesscut_called = []

    def _fake_search_tesscut(target):
        tesscut_called.append(target)
        return _FakeCutoutSearchResult()

    monkeypatch.setattr(lk, "search_lightcurve", _empty_search_lightcurve)
    monkeypatch.setattr(lk, "search_tesscut", _fake_search_tesscut)
    monkeypatch.setattr(vetter, "_tesscut_to_lc", lambda tpf: tpf)

    sectors = vetter.download_sectors(tic_id=436854143, max_sectors=5)

    assert searched_authors == [None]
    assert tesscut_called == ["TIC 436854143"]
    assert len(sectors) == 1
    assert sectors[0].sector == 72
    assert sectors[0].author == "TESScut"
    assert sectors[0].time.size == 80
    assert sectors[0].centr1 is not None and sectors[0].centr2 is not None


import pytest

from src.ctoi_vetter import (
    BTJD_OFFSET,
    CheckResult,
    Ephemeris,
    EpochResult,
    VettingOutcome,
)


def _make_dummy_outcome(tic_id: int, verdict: str, existing_ctois: int = 0) -> VettingOutcome:
    period = 3.14159
    t0_btjd = 2890.123
    ephem = Ephemeris(period=period, t0=t0_btjd, duration=2.5 / 24.0, depth=0.0012)
    row = {
        "tic_id": tic_id,
        "input_period": period,
        "input_t0_btjd": t0_btjd,
        "refined_period": round(period, 6),
        "refined_t0_btjd": round(t0_btjd, 6),
        "refined_t0_bjd": round(t0_btjd + BTJD_OFFSET, 6),
        "duration_hr": 2.5,
        "depth_ppm": 1200.0,
        "stacked_snr": 12.4,
        "n_sectors": 2,
        "sectors": "14,15",
        "latest_sector": 15,
        "exofop_same_tic_entries": existing_ctois,
        "odd_even_ratio": 0.98,
        "centroid_shift_arcsec": 0.45,
        "verdict": verdict,
        "vetted_on": "2026-12-17",
    }
    epochs = [
        EpochResult(sector=14, epoch=0, t_center=t0_btjd, n_in=75, n_expected=75, depth_ppm=1200.0, snr=8.8, status="dip"),
        EpochResult(sector=15, epoch=10, t_center=t0_btjd + 10 * period, n_in=75, n_expected=75, depth_ppm=1190.0, snr=8.7, status="dip"),
    ]
    checks = {"epoch_consistency": CheckResult(status="pass", detail="2/2 clean windows show a dip")}
    return VettingOutcome(
        row=row,
        ephemeris=ephem,
        sectors=[],
        epochs=epochs,
        checks=checks,
        verdict=verdict,
    )


def test_write_outputs_creates_ctoi_csv_only_on_pass(tmp_path, monkeypatch):
    monkeypatch.delenv("GOLD_BUCKET_NAME", raising=False)
    extras = {"Tmag": 10.5, "Teff": 5600.0, "rad": 1.02, "mass": 0.99}

    # 1. PASS candidate (first signal on TIC) -> writes dossier AND TIC<id>_01_ctoi.csv
    pass_tic = 320536559
    pass_dir = tmp_path / "pass_run"
    written_pass = write_outputs(
        _make_dummy_outcome(pass_tic, verdict="PASS", existing_ctois=0),
        extras=extras,
        gold_dir=pass_dir,
        make_plots=False,
    )

    expected_csv = pass_dir / f"TIC{pass_tic}_01_ctoi.csv"
    expected_dossier = pass_dir / f"ctoi_dossier_TIC{pass_tic}.md"
    assert expected_csv in written_pass and expected_csv.exists()
    assert expected_dossier in written_pass and expected_dossier.exists()

    df = pd.read_csv(expected_csv, dtype={"CTOI": str})
    assert len(df) == 1
    assert int(df.loc[0, "TIC"]) == pass_tic
    assert df.loc[0, "CTOI"] == f"{pass_tic}.01"
    assert df.loc[0, "Disp"] == "PC"
    assert df.loc[0, "Prop Period"] == pytest.approx(3.14159)
    assert df.loc[0, "Prop Epoch"] == pytest.approx(2890.123 + BTJD_OFFSET)
    assert df.loc[0, "Prop Depth"] == pytest.approx(1200.0)

    # 2. Multi-planet PASS candidate (1 existing ExoFOP entry) -> TIC<id>_02_ctoi.csv and CTOI <id>.02
    multi_tic = 987654321
    multi_dir = tmp_path / "multi_planet_run"
    written_multi = write_outputs(
        _make_dummy_outcome(multi_tic, verdict="PASS", existing_ctois=1),
        extras=extras,
        gold_dir=multi_dir,
        make_plots=False,
    )

    expected_multi_csv = multi_dir / f"TIC{multi_tic}_02_ctoi.csv"
    assert expected_multi_csv in written_multi and expected_multi_csv.exists()
    assert not (multi_dir / f"TIC{multi_tic}_01_ctoi.csv").exists()

    df_multi = pd.read_csv(expected_multi_csv, dtype={"CTOI": str})
    assert int(df_multi.loc[0, "TIC"]) == multi_tic
    assert df_multi.loc[0, "CTOI"] == f"{multi_tic}.02"
    assert f"Proposed {multi_tic}.02" in (multi_dir / f"ctoi_dossier_TIC{multi_tic}.md").read_text(encoding="utf-8")

    # 3. REVIEW and FAIL candidates -> omit both dossier and TIC<id>_01_ctoi.csv
    for non_pass_verdict, tic_id in (("REVIEW", 111222333), ("FAIL", 444555666)):
        out_dir = tmp_path / f"{non_pass_verdict.lower()}_run"
        written = write_outputs(
            _make_dummy_outcome(tic_id, verdict=non_pass_verdict),
            extras=extras,
            gold_dir=out_dir,
            make_plots=False,
        )
        assert not (out_dir / f"TIC{tic_id}_01_ctoi.csv").exists()
        assert not (out_dir / f"ctoi_dossier_TIC{tic_id}.md").exists()
        assert all(not p.name.endswith("_ctoi.csv") for p in written)


from src.ctoi_tracker import reclassify_vetted_candidate


def test_reclassify_vetted_candidate_pass_generates_dossier_and_ctoi_csv(tmp_path, monkeypatch):
    """Promoting a REVIEW candidate to PASS writes both the Markdown dossier and TIC<id>_01_ctoi.csv."""
    monkeypatch.delenv("GOLD_BUCKET_NAME", raising=False)

    gold_root = tmp_path / "data" / "gold"
    part_dir = gold_root / "ingest_date=2026-12-17"
    part_dir.mkdir(parents=True)

    tic_id = 320536559
    vetted_csv = part_dir / "ctoi_vetted_results.csv"
    pd.DataFrame(
        [
            {
                "tic_id": tic_id,
                "input_period": 3.14159,
                "refined_period": 3.14159,
                "refined_t0_btjd": 2890.123,
                "refined_t0_bjd": 2890.123 + BTJD_OFFSET,
                "duration_hr": 2.5,
                "depth_ppm": 1200.0,
                "stacked_snr": 12.4,
                "n_sectors": 2,
                "sectors": "14,15",
                "n_epochs_dip": 4,
                "exofop_same_tic_entries": 0,
                "odd_even_ratio": 0.98,
                "centroid_shift_arcsec": 0.45,
                "ctx_st_tmag": 10.5,
                "ctx_st_teff": 5600.0,
                "ctx_st_rad": 1.02,
                "ctx_mass": 0.99,
                "verdict": "REVIEW",
                "vetted_on": "2026-12-17",
            }
        ]
    ).to_csv(vetted_csv, index=False)

    funnel_csv = tmp_path / "data" / "ctoi_tracker.csv"
    funnel_md = tmp_path / "data" / "CTOI_TRACKER.md"

    updated_path = reclassify_vetted_candidate(
        tic_id=tic_id,
        new_verdict="PASS",
        note="Clean multi-sector dips confirmed on visual plot inspection",
        gold_root=gold_root,
        csv_path=funnel_csv,
        md_path=funnel_md,
        pool_dir=tmp_path / "empty_pool",
    )

    assert updated_path == vetted_csv
    updated_df = pd.read_csv(vetted_csv)
    assert updated_df.loc[0, "verdict"] == "PASS"
    assert "visual plot inspection" in updated_df.loc[0, "review_note"]

    dossier_path = part_dir / f"ctoi_dossier_TIC{tic_id}.md"
    ctoi_csv_path = part_dir / f"TIC{tic_id}_01_ctoi.csv"
    assert dossier_path.exists()
    assert ctoi_csv_path.exists()

    ctoi_df = pd.read_csv(ctoi_csv_path, dtype={"CTOI": str})
    assert len(ctoi_df) == 1
    assert int(ctoi_df.loc[0, "TIC"]) == tic_id
    assert ctoi_df.loc[0, "CTOI"] == f"{tic_id}.01"
    assert ctoi_df.loc[0, "Disp"] == "PC"
    assert ctoi_df.loc[0, "Prop Period"] == pytest.approx(3.14159)
    assert ctoi_df.loc[0, "Prop Epoch"] == pytest.approx(2890.123 + BTJD_OFFSET)
    assert "visual plot inspection" in ctoi_df.loc[0, "Notes"]

    funnel_df = pd.read_csv(funnel_csv)
    assert int(funnel_df.loc[0, "vetted_pass"]) == 1
    assert int(funnel_df.loc[0, "vetted_review"]) == 0




def test_reclassify_vetted_candidate_pass_and_fail(tmp_path, monkeypatch):
    """Promoting REVIEW -> PASS writes dossier + TIC<id>_01_ctoi.csv; REVIEW -> FAIL creates neither."""
    monkeypatch.delenv("GOLD_BUCKET_NAME", raising=False)

    gold_root = tmp_path / "data" / "gold"
    part_dir = gold_root / "ingest_date=2026-12-17"
    part_dir.mkdir(parents=True)

    pass_tic = 320536559
    fail_tic = 444555666
    vetted_csv = part_dir / "ctoi_vetted_results.csv"
    pd.DataFrame(
        [
            {
                "tic_id": pass_tic,
                "input_period": 3.14159,
                "refined_period": 3.14159,
                "refined_t0_btjd": 2890.123,
                "refined_t0_bjd": 2890.123 + BTJD_OFFSET,
                "duration_hr": 2.5,
                "depth_ppm": 1200.0,
                "stacked_snr": 12.4,
                "n_sectors": 2,
                "sectors": "14,15",
                "n_epochs_dip": 4,
                "exofop_same_tic_entries": 0,
                "odd_even_ratio": 0.98,
                "centroid_shift_arcsec": 0.45,
                "ctx_st_tmag": 10.5,
                "ctx_st_teff": 5600.0,
                "ctx_st_rad": 1.02,
                "ctx_mass": 0.99,
                "verdict": "REVIEW",
                "vetted_on": "2026-12-17",
            },
            {
                "tic_id": fail_tic,
                "input_period": 4.5678,
                "refined_period": 4.5678,
                "refined_t0_btjd": 2891.5,
                "refined_t0_bjd": 2891.5 + BTJD_OFFSET,
                "duration_hr": 3.0,
                "depth_ppm": 1800.0,
                "stacked_snr": 9.1,
                "n_sectors": 1,
                "sectors": "14",
                "verdict": "REVIEW",
                "vetted_on": "2026-12-17",
            },
        ]
    ).to_csv(vetted_csv, index=False)

    funnel_csv = tmp_path / "data" / "ctoi_tracker.csv"
    funnel_md = tmp_path / "data" / "CTOI_TRACKER.md"

    # 1. Promote REVIEW -> PASS
    updated_path = reclassify_vetted_candidate(
        tic_id=pass_tic,
        new_verdict="PASS",
        note="Clean multi-sector dips confirmed on visual plot inspection",
        gold_root=gold_root,
        csv_path=funnel_csv,
        md_path=funnel_md,
        pool_dir=tmp_path / "empty_pool",
    )

    assert updated_path == vetted_csv
    dossier_path = part_dir / f"ctoi_dossier_TIC{pass_tic}.md"
    ctoi_csv_path = part_dir / f"TIC{pass_tic}_01_ctoi.csv"
    assert dossier_path.exists()
    assert ctoi_csv_path.exists()

    ctoi_df = pd.read_csv(ctoi_csv_path, dtype={"CTOI": str})
    assert len(ctoi_df) == 1
    assert int(ctoi_df.loc[0, "TIC"]) == pass_tic
    assert ctoi_df.loc[0, "CTOI"] == f"{pass_tic}.01"
    assert ctoi_df.loc[0, "Disp"] == "PC"
    assert ctoi_df.loc[0, "Prop Period"] == pytest.approx(3.14159)
    assert ctoi_df.loc[0, "Prop Epoch"] == pytest.approx(2890.123 + BTJD_OFFSET)
    assert "visual plot inspection" in ctoi_df.loc[0, "Notes"]

    # 2. Reject REVIEW -> FAIL (must NOT create dossier or _ctoi.csv)
    reclassify_vetted_candidate(
        tic_id=fail_tic,
        new_verdict="FAIL",
        note="Crowded neighbor contamination confirmed",
        gold_root=gold_root,
        csv_path=funnel_csv,
        md_path=funnel_md,
        pool_dir=tmp_path / "empty_pool",
    )

    assert not (part_dir / f"ctoi_dossier_TIC{fail_tic}.md").exists()
    assert not (part_dir / f"TIC{fail_tic}_01_ctoi.csv").exists()

    updated_df = pd.read_csv(vetted_csv)
    verdicts_by_tic = dict(zip(updated_df["tic_id"], updated_df["verdict"]))
    assert verdicts_by_tic[pass_tic] == "PASS"
    assert verdicts_by_tic[fail_tic] == "FAIL"

    funnel_df = pd.read_csv(funnel_csv)
    assert int(funnel_df.loc[0, "vetted_pass"]) == 1
    assert int(funnel_df.loc[0, "vetted_fail"]) == 1
    assert int(funnel_df.loc[0, "vetted_review"]) == 0


def test_difference_image_centroid_passes_on_target_and_fails_neb():
    from types import SimpleNamespace

    import numpy as np

    from src.ctoi_vetter import Ephemeris, check_difference_image_centroid

    ephem = Ephemeris(period=1.627, t0=3352.416, duration=2.0 / 24.0, depth=0.006)
    t = np.linspace(3340.0, 3364.0, 4000)
    phase = ((t - ephem.t0 + 0.5 * ephem.period) % ephem.period) - 0.5 * ephem.period
    in_tr = np.abs(phase) <= 0.5 * ephem.duration

    yy, xx = np.mgrid[0:11, 0:11]
    rng = np.random.default_rng(42)
    base = 500.0 * np.exp(-((xx - 5.0) ** 2 + (yy - 5.0) ** 2) / 1.5)
    cube = base[None, :, :] + rng.normal(0, 2.0, size=(len(t), 11, 11))

    # Case 1: Transit centered on target at (5.0, 5.0) -> PASS
    cube_on = cube.copy()
    cube_on[in_tr] -= 40.0 * np.exp(-((xx - 5.0) ** 2 + (yy - 5.0) ** 2) / 1.5)[None, :, :]
    tpf_on = SimpleNamespace(time=SimpleNamespace(value=t), flux=SimpleNamespace(value=cube_on), wcs=None)
    chk_on, info_on = check_difference_image_centroid(354032501, ephem, [], tpf_override=tpf_on)
    assert chk_on.status == "pass"
    assert info_on["offset_px"] < 0.25

    # Case 2: NEB ~2.4 px south at (5.8, 2.9) -> FAIL
    cube_neb = cube.copy()
    cube_neb[in_tr] -= 80.0 * np.exp(-((xx - 5.8) ** 2 + (yy - 2.9) ** 2) / 1.5)[None, :, :]
    tpf_neb = SimpleNamespace(time=SimpleNamespace(value=t), flux=SimpleNamespace(value=cube_neb), wcs=None)
    chk_neb, info_neb = check_difference_image_centroid(354032501, ephem, [], tpf_override=tpf_neb)
    assert chk_neb.status == "fail"
    assert info_neb["offset_px"] > 2.0


def test_run_blind_ctoi_sweep_auto_vet_triggers_vetter_for_unvetted_candidates(tmp_path, monkeypatch):
    import pandas as pd

    import src.ctoi_discovery as discovery
    import src.ctoi_vetter as vetter

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GOLD_BUCKET_NAME", raising=False)

    monkeypatch.setattr(
        discovery,
        "query_unalerted_nearby_tics",
        lambda **kwargs: pd.DataFrame(
            [{"tic_id": "999888777", "st_tmag": 13.1, "st_teff": 3500.0, "st_rad": 0.45, "sy_dist": 65.0}]
        ),
    )
    monkeypatch.setattr(
        discovery,
        "scan_tic_lightcurve",
        lambda **kwargs: {
            "tic_id": "999888777",
            "sectors_analyzed": 2,
            "period_match_catalog": None,
            "period_harmonic_multiple": None,
            "bls_status": "ok",
            "bls_period_days": 4.25,
            "bls_t0": 3100.5,
            "bls_duration_hours": 1.8,
            "bls_depth_ppm": 2400.0,
            "bls_sde": 11.2,
            "bls_verified": True,
        },
    )
    monkeypatch.setattr(discovery, "check_odd_even_transit_consistency", lambda **kwargs: 0.94)

    vetter_calls: list[list[str]] = []
    monkeypatch.setattr(vetter, "main", lambda argv=None: vetter_calls.append(list(argv or [])) or 0)
    monkeypatch.setattr(vetter, "load_previously_vetted_tics", lambda gold_root=None: set())

    # 1. auto_vet=True with unvetted candidate -> calls vetter.main([])
    discovery.run_blind_ctoi_sweep(limit=1, skip_scanned=False, auto_vet=True)
    assert vetter_calls == [[]]

    # 2. Already vetted -> skips vetter.main
    vetter_calls.clear()
    monkeypatch.setattr(vetter, "load_previously_vetted_tics", lambda gold_root=None: {999888777})
    discovery.run_blind_ctoi_sweep(limit=1, skip_scanned=False, auto_vet=True)
    assert vetter_calls == []


