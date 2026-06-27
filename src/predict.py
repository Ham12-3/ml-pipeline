from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.utils import load_config, resolve_path, setup_logging


logger = logging.getLogger(__name__)


def load_artifacts(config: dict[str, Any]) -> tuple[Any, Any, Any | None, dict[str, Any]]:
    """Load model, preprocessor, optional target encoder, and feature metadata."""
    paths = config["paths"]
    processed_dir = resolve_path(paths["processed_dir"])
    model_path = resolve_path(paths["models_dir"]) / paths.get(
        "model_filename", "model.joblib"
    )

    metadata_path = processed_dir / "feature_metadata.json"
    preprocessor_path = processed_dir / "preprocessor.joblib"
    target_encoder_path = processed_dir / "target_encoder.joblib"

    missing = [
        path
        for path in (model_path, metadata_path, preprocessor_path)
        if not path.exists()
    ]
    if missing:
        missing_list = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing model artifacts: {missing_list}. Run python -m src.pipeline first."
        )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    target_encoder = joblib.load(target_encoder_path) if target_encoder_path.exists() else None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, preprocessor, target_encoder, metadata


def predict_record(record: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Predict a single record using saved pipeline artifacts."""
    config = config or load_config()
    model, preprocessor, target_encoder, metadata = load_artifacts(config)

    source_columns = metadata["source_columns"]
    missing_columns = [column for column in source_columns if column not in record]
    if missing_columns:
        raise ValueError(f"Missing input fields: {', '.join(missing_columns)}")

    input_frame = pd.DataFrame([{column: record[column] for column in source_columns}])
    feature_array = preprocessor.transform(input_frame)
    feature_frame = pd.DataFrame(feature_array, columns=metadata["feature_names"])
    prediction = model.predict(feature_frame)

    if metadata["task"] == "classification" and target_encoder is not None:
        label = target_encoder.inverse_transform(prediction)[0]
        result: dict[str, Any] = {"prediction": str(label)}

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(feature_frame)[0]
            result["probabilities"] = {
                str(class_name): float(probability)
                for class_name, probability in zip(
                    target_encoder.classes_,
                    probabilities,
                    strict=True,
                )
            }
        return result

    return {"prediction": float(prediction[0])}


def prompt_for_record(fields: list[str]) -> dict[str, Any]:
    """Collect a single prediction record from the terminal."""
    print("Enter values for one penguin record.")
    values: dict[str, Any] = {}
    for field in fields:
        raw_value = input(f"{field}: ").strip()
        try:
            values[field] = float(raw_value)
        except ValueError:
            values[field] = raw_value
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict with the saved ML model.")
    parser.add_argument("--island", help="Island name, for example Biscoe")
    parser.add_argument("--bill-length-mm", type=float, help="Bill length in millimeters")
    parser.add_argument("--bill-depth-mm", type=float, help="Bill depth in millimeters")
    parser.add_argument("--flipper-length-mm", type=float, help="Flipper length in millimeters")
    parser.add_argument("--body-mass-g", type=float, help="Body mass in grams")
    parser.add_argument("--sex", help="Sex, for example male or female")
    parser.add_argument("--year", type=int, help="Observation year")
    parser.add_argument(
        "--input-json",
        type=Path,
        help="Optional path to a JSON file containing one input record.",
    )
    return parser


def record_from_args(args: argparse.Namespace, source_columns: list[str]) -> dict[str, Any]:
    if args.input_json:
        return json.loads(args.input_json.read_text(encoding="utf-8"))

    record = {
        "island": args.island,
        "bill_length_mm": args.bill_length_mm,
        "bill_depth_mm": args.bill_depth_mm,
        "flipper_length_mm": args.flipper_length_mm,
        "body_mass_g": args.body_mass_g,
        "sex": args.sex,
        "year": args.year,
    }

    if all(record.get(column) is not None for column in source_columns):
        return record

    return prompt_for_record(source_columns)


def main() -> None:
    setup_logging()
    config = load_config()
    _, _, _, metadata = load_artifacts(config)
    source_columns = metadata["source_columns"]

    parser = build_parser()
    args = parser.parse_args()
    record = record_from_args(args, source_columns)
    result = predict_record(record, config)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
