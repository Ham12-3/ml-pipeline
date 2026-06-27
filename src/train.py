from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.utils import ensure_directories, load_config, resolve_path, setup_logging


logger = logging.getLogger(__name__)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: str,
    random_state: int,
) -> RandomForestClassifier | RandomForestRegressor:
    """Train a baseline sklearn model."""
    if task == "regression":
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",
        )

    model.fit(X_train, y_train)
    return model


def run(config: dict[str, Any] | None = None) -> Path:
    """Train and save the baseline model."""
    config = config or load_config()
    ensure_directories(config)

    paths = config["paths"]
    processed_dir = resolve_path(paths["processed_dir"])
    model_path = resolve_path(paths["models_dir"]) / paths.get(
        "model_filename", "model.joblib"
    )

    metadata = json.loads(
        (processed_dir / "feature_metadata.json").read_text(encoding="utf-8")
    )
    X_train = pd.read_csv(processed_dir / "X_train.csv")
    y_train = pd.read_csv(processed_dir / "y_train.csv").iloc[:, 0]

    logger.info("Training %s model on %s rows", metadata["task"], len(X_train))
    model = train_model(
        X_train=X_train,
        y_train=y_train,
        task=metadata["task"],
        random_state=int(metadata.get("random_state", 42)),
    )
    joblib.dump(model, model_path)
    logger.info("Saved model to %s", model_path)
    return model_path


def main() -> None:
    setup_logging()
    run()


if __name__ == "__main__":
    main()
