from pathlib import Path

import pandas as pd

from src.clean import clean_dataframe, normalize_column_name


def test_normalize_column_name() -> None:
    assert normalize_column_name("Bill Length (mm)") == "bill_length_mm"
    assert normalize_column_name(" source URL ") == "source_url"


def test_clean_dataframe_removes_duplicates_and_fills_missing_values() -> None:
    fixture = Path(__file__).parent / "fixtures" / "sample_raw.csv"
    raw = pd.read_csv(fixture)

    cleaned = clean_dataframe(raw, target_column="Species")

    assert len(cleaned) == 3
    assert cleaned.columns.tolist() == [
        "species",
        "island",
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
        "sex",
        "year",
        "source_url",
        "scrape_time_utc",
    ]
    assert cleaned["flipper_length_mm"].isna().sum() == 0
    assert cleaned["sex"].isna().sum() == 0
    assert cleaned["body_mass_g"].dtype.kind in {"i", "f"}
