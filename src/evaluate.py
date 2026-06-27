from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.utils import ensure_directories, load_config, resolve_path, setup_logging


logger = logging.getLogger(__name__)


def evaluate_classification(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels: list[str],
) -> dict[str, Any]:
    """Compute classification metrics."""
    return {
        "task": "classification",
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def evaluate_regression(y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
    """Compute regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "task": "regression",
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": math.sqrt(mse),
        "r2": r2_score(y_true, y_pred),
    }


def run(config: dict[str, Any] | None = None) -> Path:
    """Evaluate the saved model and write metrics JSON."""
    config = config or load_config()
    ensure_directories(config)

    paths = config["paths"]
    processed_dir = resolve_path(paths["processed_dir"])
    reports_dir = resolve_path(paths["reports_dir"])
    model_path = resolve_path(paths["models_dir"]) / paths.get(
        "model_filename", "model.joblib"
    )
    metrics_path = reports_dir / paths.get("metrics_filename", "metrics.json")

    metadata = json.loads(
        (processed_dir / "feature_metadata.json").read_text(encoding="utf-8")
    )
    X_test = pd.read_csv(processed_dir / "X_test.csv")
    y_test = pd.read_csv(processed_dir / "y_test.csv").iloc[:, 0]
    model = joblib.load(model_path)

    logger.info("Evaluating model from %s", model_path)
    predictions = pd.Series(model.predict(X_test))
    if metadata["task"] == "regression":
        metrics = evaluate_regression(y_test, predictions)
    else:
        metrics = evaluate_classification(
            y_test,
            predictions,
            labels=metadata.get("target_classes", []),
        )

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved metrics to %s", metrics_path)
    return metrics_path


def main() -> None:
    setup_logging()
    run()


if __name__ == "__main__":
    main()
