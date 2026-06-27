# ML Pipeline

A small end-to-end Python 3.11+ machine learning pipeline.

By default, the project fetches the public Palmer Penguins dataset from a configurable URL, saves the raw data, cleans it, builds model-ready features, trains a baseline classifier, evaluates it, and saves the trained model.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

The pipeline reads defaults from `config.yaml`. Values in `.env` can override selected settings, such as `SOURCE_URL` and `REQUEST_DELAY_SECONDS`.

## Run the Full Pipeline

One-command Windows runner:

```bash
.\run_pipeline.ps1
```

Or from Command Prompt:

```bash
run_pipeline.bat
```

The runner creates `.venv` if needed, installs dependencies, creates `.env` from `.env.example` if needed, runs tests, and then runs the pipeline.

Direct Python command:

```bash
python -m src.pipeline
```

This runs:

```text
scrape -> clean -> features -> train -> evaluate
```

## Run Individual Steps

```bash
python -m src.scrape
python -m src.clean
python -m src.features
python -m src.train
python -m src.evaluate
```

## Make a Prediction

After the pipeline has created `models/model.joblib`, you can make a one-record prediction:

```bash
python -m src.predict --island Biscoe --bill-length-mm 46.5 --bill-depth-mm 14.4 --flipper-length-mm 217 --body-mass-g 4900 --sex female --year 2008
```

If you run the command without values, it prompts you interactively:

```bash
python -m src.predict
```

## Outputs

- Raw scraped data: `data/raw/raw.csv`
- Cleaned data: `data/processed/cleaned.csv`
- Feature splits: `data/processed/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`
- Feature metadata and encoders: `data/processed/feature_metadata.json`, `preprocessor.joblib`, `target_encoder.joblib`
- Trained model: `models/model.joblib`
- Evaluation report: `reports/metrics.json`

## Scraping Notes

The scraper is intentionally conservative:

- Uses a clear `User-Agent`
- Checks `robots.txt` before fetching
- Adds a polite request delay
- Does not bypass login, paywalls, CAPTCHA, rate limits, or other access controls
- Stores `source_url` and `scrape_time_utc` on every record

## Tests

```bash
pytest
```

The tests cover cleaning behavior and feature generation using `tests/fixtures/sample_raw.csv`.
