import pandas as pd
from src.transform_parquet import transform_exoplanet_data


def test_transform_filters_missing_identifiers():
    raw_df = pd.DataFrame([
        {
            "pl_name": "TOI-700 d",
            "hostname": "TOI-700",
            "discoverymethod": "Transit",
            "disc_year": 2020,
            "disc_facility": "Transiting Exoplanet Survey Satellite (TESS)",
            "pl_rade": 1.19,
            "pl_eqt": 268.0,
        },
        {
            "pl_name": None,
            "hostname": "TOI-999",
            "discoverymethod": "Transit",
            "disc_year": 2021,
            "disc_facility": "TESS",
            "pl_rade": 1.5,
            "pl_eqt": 250.0,
        },
    ])

    cleaned = transform_exoplanet_data(raw_df)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["pl_name"] == "TOI-700 d"


def test_habitable_candidate_classification():
    raw_df = pd.DataFrame([
        # Habitable candidate: radius 1.19 (0.5-2.5), temp 268K (180-310K)
        {
            "pl_name": "TOI-700 d",
            "hostname": "TOI-700",
            "discoverymethod": "Transit",
            "disc_year": 2020,
            "disc_facility": "TESS",
            "pl_rade": 1.19,
            "pl_eqt": 268.0,
        },
        # Hot Jupiter: too large and too hot
        {
            "pl_name": "WASP-12 b",
            "hostname": "WASP-12",
            "discoverymethod": "Transit",
            "disc_year": 2008,
            "disc_facility": "SuperWASP",
            "pl_rade": 19.0,
            "pl_eqt": 2500.0,
        },
        # Missing equilibrium temp -> should default to False without crashing
        {
            "pl_name": "Kepler-186 f",
            "hostname": "Kepler-186",
            "discoverymethod": "Transit",
            "disc_year": 2014,
            "disc_facility": "Kepler",
            "pl_rade": 1.17,
            "pl_eqt": None,
        },
    ])

    cleaned = transform_exoplanet_data(raw_df)
    results = dict(zip(cleaned["pl_name"], cleaned["is_habitable_candidate"]))

    assert results["TOI-700 d"] is True
    assert results["WASP-12 b"] is False
    assert results["Kepler-186 f"] is False
