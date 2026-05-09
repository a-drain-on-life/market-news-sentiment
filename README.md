# Market News Sentiment Analyzer

This project builds intraday market-sentiment features from Alpaca News headlines. It fetches market-related headlines, scores each headline with FinBERT, and aggregates the scores into snapshot rows that can be joined to trading or research workflows.

## What it does

- Fetches historical or live headline data from the Alpaca News API.
- Runs `ProsusAI/finbert` over headlines to estimate positive, negative, and neutral probabilities.
- Aggregates headline-level scores into cumulative market snapshots at 9:30, 9:45, and 10:00 AM ET.
- Writes feature rows with `timestamp`, `sentiment_score`, `positive`, `negative`, `neutral`, and `headline_count`.
- Supports a one-time historical backfill and a live scheduler for trading-day snapshots.

## Repository safety

The repository is configured so local secrets and generated data are not committed:

- `.env` and other local environment files are ignored.
- Generated `.parquet` checkpoints and `.csv` outputs are ignored.
- Python caches, virtual environments, logs, and local editor files are ignored.
- A local git pre-commit hook blocks common secret/data files before commits.
- `.pre-commit-config.yaml` is included for optional additional checks with the `pre-commit` package.

The current local data files are intentionally left on disk for your use, but they are ignored by git.

## Requirements

- Python 3.10+
- An Alpaca account with News API access
- CUDA-capable GPU for FinBERT inference
- PyTorch installed with CUDA support

Install PyTorch first using the command appropriate for your CUDA version. For CUDA 12.4:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Then install the remaining dependencies:

```powershell
pip install -r requirements.txt
```

## Configuration

Create a local `.env` file from the template:

```powershell
Copy-Item .env.example .env
```

Fill in:

```text
ALPACA_API_KEY=...
ALPACA_API_SECRET=...
```

Backfill dates, symbols, snapshot times, and output filenames are configured in `config.py`. `HISTORICAL_START` and `HISTORICAL_END` can also be overridden with environment variables.

## Usage

Run the historical pipeline:

```powershell
python main.py backfill
```

This performs three stages:

1. Fetch and checkpoint raw headlines.
2. Score headlines with FinBERT.
3. Aggregate snapshot-level features.

Run the live scheduler:

```powershell
python main.py live
```

The scheduler loads FinBERT once, then runs on NYSE trading days at the configured ET snapshot times.

## Project layout

- `main.py` - command-line entry point for backfill and live modes.
- `config.py` - API settings, symbols, dates, model, and output paths.
- `alpaca_client.py` - async Alpaca News API client with retry and rate limiting.
- `sentiment.py` - FinBERT loading and batched GPU inference.
- `aggregate.py` - snapshot feature aggregation over NYSE trading days.
- `historical_backfill.py` - checkpointed historical fetch, inference, and aggregation flow.
- `scheduler.py` - live trading-day scheduler for intraday snapshots.

## Notes

The default symbol universe focuses on broad market ETFs, macro instruments, sector ETFs, and large-cap names that commonly receive market-moving headlines. Adjust `SYMBOLS` in `config.py` for a different research universe.
