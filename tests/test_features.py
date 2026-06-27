from pathlib import Path

import pandas as pd

from src.clean import clean_dataframe
from src.features import create_feature_splits


def test_create_feature_splits_outputs_model_ready_files(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "sample_raw.csv"
    cleaned = clean_dataframe(pd.read_csv(fixture), target_column="Species")

    result = create_feature_splits(
        cleaned_data=cleaned,
        processed_dir=tmp_path,
        target_column="Species",
        test_size=0.34,
        random_state=42,
    )

    assert result["metadata"]["task"] == "classification"
    assert "source_url" not in result["metadata"]["feature_names"]
    assert (tmp_path / "X_train.csv").exists()
    assert (tmp_path / "X_test.csv").exists()
    assert (tmp_path / "y_train.csv").exists()
    assert (tmp_path / "y_test.csv").exists()
    assert (tmp_path / "preprocessor.joblib").exists()

    X_train = pd.read_csv(tmp_path / "X_train.csv")
    assert not X_train.empty
    assert all(column != "species" for column in X_train.columns)
