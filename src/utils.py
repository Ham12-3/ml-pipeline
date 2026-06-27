from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def setup_logging(level: str | None = None) -> None:
    """Configure consistent logging for CLI modules."""
    log_level = level or os.getenv("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def resolve_path(path_value: str | Path) -> Path:
    """Resolve project-relative paths without hardcoding absolute locations."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and apply simple environment overrides."""
    load_dotenv(PROJECT_ROOT / ".env")

    path = resolve_path(config_path or "config.yaml")
    with path.open("r", encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file) or {}

    source_url = os.getenv("SOURCE_URL")
    if source_url:
        config.setdefault("source", {})["url"] = source_url

    delay = os.getenv("REQUEST_DELAY_SECONDS")
    if delay:
        config.setdefault("source", {})["request_delay_seconds"] = float(delay)

    return config


def ensure_directories(config: dict[str, Any]) -> None:
    """Create configured output directories if they do not exist."""
    paths = config.get("paths", {})
    for key in ("raw_dir", "processed_dir", "models_dir", "reports_dir"):
        if key in paths:
            resolve_path(paths[key]).mkdir(parents=True, exist_ok=True)
