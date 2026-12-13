from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

from src.bedrock_analyst import generate_local_fallback_report, invoke_bedrock_analyst
from src.ingest_nasa import fetch_tap_table, run_ingestion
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
