from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_directories, load_config, resolve_path, setup_logging


logger = logging.getLogger(__name__)


def normalize_column_name(column: str) -> str:
    """Convert a column name to a predictable snake_case form."""
    normalized = column.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    return normalized.strip("_")


def normalize_column_names(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.copy()
    cleaned.columns = [normalize_column_name(str(column)) for column in cleaned.columns]
    return cleaned


def clean_dataframe(data: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Clean raw records into a stable tabular dataset."""
    cleaned = normalize_column_names(data)
    target_column = normalize_column_name(target_column)

    if target_column not in cleaned.columns:
        raise ValueError(f"Target column '{target_column}' not found")

    before = len(cleaned)
    dedupe_subset = [column for column in cleaned.columns if column != "scrape_time_utc"]
    cleaned = cleaned.drop_duplicates(subset=dedupe_subset)
    logger.info("Removed %s duplicate rows", before - len(cleaned))

    cleaned = cleaned.dropna(subset=[target_column])

    for column in cleaned.columns:
        if column == target_column:
            continue

        numeric_candidate = pd.to_numeric(cleaned[column], errors="coerce")
        mostly_numeric = numeric_candidate.notna().mean() >= 0.8

        if mostly_numeric:
            cleaned[column] = numeric_candidate
            fill_value = cleaned[column].median()
            cleaned[column] = cleaned[column].fillna(fill_value)
        else:
            cleaned[column] = cleaned[column].astype("string").str.strip()
            mode = cleaned[column].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            cleaned[column] = cleaned[column].fillna(fill_value)
            cleaned[column] = cleaned[column].replace("", fill_value)

    cleaned[target_column] = cleaned[target_column].astype("string").str.strip()
    return cleaned.reset_index(drop=True)


def run(config: dict[str, Any] | None = None) -> Path:
    """Load raw data, clean it, and save the processed CSV."""
    config = config or load_config()
    ensure_directories(config)

    paths = config["paths"]
    raw_path = resolve_path(paths["raw_dir"]) / paths.get("raw_filename", "raw.csv")
    output_path = resolve_path(paths["processed_dir"]) / paths.get(
        "cleaned_filename", "cleaned.csv"
    )

    logger.info("Loading raw data from %s", raw_path)
    raw_data = pd.read_csv(raw_path)
    cleaned = clean_dataframe(raw_data, config["data"]["target_column"])
    cleaned.to_csv(output_path, index=False)
    logger.info("Saved %s cleaned rows to %s", len(cleaned), output_path)
    return output_path


def main() -> None:
    setup_logging()
    run()


if __name__ == "__main__":
    main()
