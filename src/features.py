from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.clean import normalize_column_name
from src.utils import ensure_directories, load_config, resolve_path, setup_logging


logger = logging.getLogger(__name__)
METADATA_COLUMNS = {"source_url", "scrape_time_utc"}


def infer_task(target: pd.Series) -> str:
    """Infer a simple classification/regression task type from the target."""
    if pd.api.types.is_numeric_dtype(target) and target.nunique(dropna=True) > 10:
        return "regression"
    return "classification"


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing for numeric and categorical columns."""
    numeric_columns = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def create_feature_splits(
    cleaned_data: pd.DataFrame,
    processed_dir: Path,
    target_column: str,
    test_size: float,
    random_state: int,
) -> dict[str, Any]:
    """Encode, scale, split, and save model-ready feature matrices."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    target_column = normalize_column_name(target_column)

    if target_column not in cleaned_data.columns:
        raise ValueError(f"Target column '{target_column}' not found")

    model_input_columns = [
        column
        for column in cleaned_data.columns
        if column not in {target_column, *METADATA_COLUMNS}
    ]
    X = cleaned_data[model_input_columns]
    y = cleaned_data[target_column]
    task = infer_task(y)

    if task == "classification":
        target_encoder = LabelEncoder()
        y_encoded = pd.Series(target_encoder.fit_transform(y), name=target_column)
        joblib.dump(target_encoder, processed_dir / "target_encoder.joblib")
        target_classes = target_encoder.classes_.tolist()
        stratify = y_encoded if y_encoded.value_counts().min() >= 2 else None
    else:
        y_encoded = pd.to_numeric(y, errors="raise").rename(target_column)
        target_classes = []
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    preprocessor = build_preprocessor(X_train)
    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train_df = pd.DataFrame(X_train_array, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_array, columns=feature_names, index=X_test.index)

    paths = {
        "X_train": processed_dir / "X_train.csv",
        "X_test": processed_dir / "X_test.csv",
        "y_train": processed_dir / "y_train.csv",
        "y_test": processed_dir / "y_test.csv",
        "preprocessor": processed_dir / "preprocessor.joblib",
        "metadata": processed_dir / "feature_metadata.json",
    }

    X_train_df.to_csv(paths["X_train"], index=False)
    X_test_df.to_csv(paths["X_test"], index=False)
    y_train.to_frame().to_csv(paths["y_train"], index=False)
    y_test.to_frame().to_csv(paths["y_test"], index=False)
    joblib.dump(preprocessor, paths["preprocessor"])

    metadata = {
        "task": task,
        "target_column": target_column,
        "target_classes": target_classes,
        "feature_names": feature_names,
        "source_columns": model_input_columns,
        "random_state": random_state,
        "test_size": test_size,
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Saved feature splits with %s train rows, %s test rows, and %s features",
        len(X_train_df),
        len(X_test_df),
        len(feature_names),
    )
    return {"paths": paths, "metadata": metadata}


def run(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load cleaned data and create feature files."""
    config = config or load_config()
    ensure_directories(config)

    paths = config["paths"]
    processed_dir = resolve_path(paths["processed_dir"])
    cleaned_path = processed_dir / paths.get("cleaned_filename", "cleaned.csv")

    logger.info("Loading cleaned data from %s", cleaned_path)
    cleaned_data = pd.read_csv(cleaned_path)
    return create_feature_splits(
        cleaned_data=cleaned_data,
        processed_dir=processed_dir,
        target_column=config["data"]["target_column"],
        test_size=float(config["data"].get("test_size", 0.2)),
        random_state=int(config["data"].get("random_state", 42)),
    )


def main() -> None:
    setup_logging()
    run()


if __name__ == "__main__":
    main()
