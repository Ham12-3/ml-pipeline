from __future__ import annotations

import logging

from src import clean, evaluate, features, scrape, train
from src.utils import ensure_directories, load_config, setup_logging


logger = logging.getLogger(__name__)


def run_pipeline() -> None:
    """Run the full ML workflow in order."""
    config = load_config()
    ensure_directories(config)

    logger.info("Starting scrape step")
    scrape.run(config)

    logger.info("Starting clean step")
    clean.run(config)

    logger.info("Starting feature step")
    features.run(config)

    logger.info("Starting train step")
    train.run(config)

    logger.info("Starting evaluate step")
    evaluate.run(config)

    logger.info("Pipeline completed successfully")


def main() -> None:
    setup_logging()
    run_pipeline()


if __name__ == "__main__":
    main()
