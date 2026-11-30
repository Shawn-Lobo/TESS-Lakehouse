import pandas as pd
import pytest

from src.bedrock_analyst import generate_local_fallback_report, invoke_bedrock_analyst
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


def test_bedrock_offline_fallback(monkeypatch):
    """Ensure Bedrock analyst runs safely in offline mode without AWS credentials."""
    monkeypatch.setenv("ENABLE_BEDROCK", "false")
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
