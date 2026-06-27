from __future__ import annotations

import io
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import robotparser
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.utils import ensure_directories, load_config, resolve_path, setup_logging


logger = logging.getLogger(__name__)


def check_robots_txt(url: str, user_agent: str) -> bool:
    """Return whether robots.txt allows this user agent to fetch the URL."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = robotparser.RobotFileParser(robots_url)
    parser.read()
    return parser.can_fetch(user_agent, url)


def fetch_data(source_config: dict[str, Any]) -> requests.Response:
    """Fetch data from the configured source with polite request behavior."""
    url = source_config["url"]
    user_agent = source_config.get("user_agent", "ml-pipeline-example/1.0")
    delay_seconds = float(source_config.get("request_delay_seconds", 1.0))
    timeout_seconds = float(source_config.get("timeout_seconds", 20))

    if source_config.get("respect_robots_txt", True):
        logger.info("Checking robots.txt for %s", url)
        if not check_robots_txt(url, user_agent):
            raise PermissionError(f"robots.txt does not allow fetching {url}")

    logger.info("Waiting %.2f seconds before request", delay_seconds)
    time.sleep(delay_seconds)

    logger.info("Fetching data from %s", url)
    response = requests.get(
        url,
        headers={"User-Agent": user_agent},
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return response


def parse_html_table(html: str, selector: str | None = None) -> pd.DataFrame:
    """Parse a simple HTML table using BeautifulSoup."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.select_one(selector) if selector else soup.find("table")
    if table is None:
        raise ValueError("No HTML table found in response")

    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [cell.get_text(strip=True) for cell in tr.find_all(["th", "td"])]
        if cells:
            rows.append(cells)

    if len(rows) < 2:
        raise ValueError("HTML table does not contain enough rows")

    headers = rows[0]
    return pd.DataFrame(rows[1:], columns=headers)


def parse_response(response: requests.Response, source_config: dict[str, Any]) -> pd.DataFrame:
    """Parse CSV, JSON, or simple HTML table responses into a DataFrame."""
    source_format = source_config.get("format", "csv").lower()

    if source_format == "csv":
        return pd.read_csv(io.StringIO(response.text))

    if source_format == "json":
        payload = response.json()
        return pd.json_normalize(payload)

    if source_format == "html":
        return parse_html_table(response.text, source_config.get("html_table_selector"))

    raise ValueError(f"Unsupported source format: {source_format}")


def save_raw_data(data: pd.DataFrame, config: dict[str, Any]) -> Path:
    """Save raw scraped records with source metadata."""
    ensure_directories(config)
    paths = config["paths"]
    output_path = resolve_path(paths["raw_dir"]) / paths.get("raw_filename", "raw.csv")
    data.to_csv(output_path, index=False)
    logger.info("Saved %s raw rows to %s", len(data), output_path)
    return output_path


def run(config: dict[str, Any] | None = None) -> Path:
    """Fetch, parse, annotate, and save raw data."""
    config = config or load_config()
    response = fetch_data(config["source"])
    data = parse_response(response, config["source"])

    scrape_time = datetime.now(timezone.utc).isoformat()
    data["source_url"] = config["source"]["url"]
    data["scrape_time_utc"] = scrape_time

    return save_raw_data(data, config)


def main() -> None:
    setup_logging()
    run()


if __name__ == "__main__":
    main()
