"""
One-time historical backfill.

Checkpointed at two stages so a crash never forces a full restart:
  1. raw_headlines.parquet - after API fetch
  2. headline_sentiments.parquet - after GPU inference
"""

import time
from pathlib import Path

import pandas as pd

from aggregate import build_snapshot_features
from alpaca_client import articles_to_records, fetch_news
from config import HISTORICAL_END, HISTORICAL_START, OUTPUT_FILE
from config import RAW_HEADLINES_FILE, SENTIMENT_SCORES_FILE
from sentiment import load_model, run_sentiment


def _separator(label: str):
    print(f"\n{'-' * 60}")
    print(f"  {label}")
    print(f"{'-' * 60}")


async def _fetch_stage() -> pd.DataFrame:
    _separator("STAGE 1 / 3 - Fetch news from Alpaca")
    raw_path = Path(RAW_HEADLINES_FILE)

    if raw_path.exists():
        size_mb = raw_path.stat().st_size / 1e6
        print(f"  Checkpoint found: {RAW_HEADLINES_FILE} ({size_mb:.1f} MB) - skipping API fetch")
        t0 = time.monotonic()
        df = pd.read_parquet(raw_path)
        print(f"  Loaded {len(df):,} headlines in {time.monotonic() - t0:.1f}s")
        print(f"  Date range: {df['published_at'].min()} -> {df['published_at'].max()}")
        return df

    print("  No checkpoint found - starting full fetch ...")
    t0 = time.monotonic()
    articles = await fetch_news(HISTORICAL_START, HISTORICAL_END)
    records = articles_to_records(articles)

    df = pd.DataFrame(records)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df = df.sort_values("published_at").reset_index(drop=True)
    df.to_parquet(raw_path, index=False)

    size_mb = raw_path.stat().st_size / 1e6
    print(
        f"  Saved {len(df):,} headlines -> {RAW_HEADLINES_FILE} ({size_mb:.1f} MB) "
        f"in {time.monotonic() - t0:.1f}s"
    )
    return df


def _infer_stage(df: pd.DataFrame) -> pd.DataFrame:
    _separator("STAGE 2 / 3 - FinBERT GPU inference")
    scores_path = Path(SENTIMENT_SCORES_FILE)

    if scores_path.exists():
        size_mb = scores_path.stat().st_size / 1e6
        print(f"  Checkpoint found: {SENTIMENT_SCORES_FILE} ({size_mb:.1f} MB) - skipping inference")
        t0 = time.monotonic()
        df = pd.read_parquet(scores_path)
        print(f"  Loaded {len(df):,} scored headlines in {time.monotonic() - t0:.1f}s")
        return df

    print("  No checkpoint found - loading model and running inference ...")
    t0 = time.monotonic()
    tokenizer, model = load_model()
    scores = run_sentiment(df["headline"].tolist(), tokenizer, model)

    df = df.copy()
    df["positive"] = scores[:, 0]
    df["negative"] = scores[:, 1]
    df["neutral"] = scores[:, 2]
    df.to_parquet(scores_path, index=False)

    size_mb = scores_path.stat().st_size / 1e6
    print(
        f"  Saved scored headlines -> {SENTIMENT_SCORES_FILE} ({size_mb:.1f} MB) "
        f"in {time.monotonic() - t0:.1f}s"
    )

    avg_pos = df["positive"].mean()
    avg_neg = df["negative"].mean()
    avg_neu = df["neutral"].mean()
    print(f"  Avg sentiment across corpus - pos: {avg_pos:.3f}  neg: {avg_neg:.3f}  neu: {avg_neu:.3f}")
    return df


async def run():
    wall_t0 = time.monotonic()
    print("=" * 60)
    print("  SENTIMENT BACKFILL")
    print(f"  {HISTORICAL_START} -> {HISTORICAL_END}")
    print("=" * 60)

    df = await _fetch_stage()
    df = _infer_stage(df)

    _separator("STAGE 3 / 3 - Aggregate snapshot features")
    t0 = time.monotonic()
    features = build_snapshot_features(df, HISTORICAL_START, HISTORICAL_END)
    features.to_csv(OUTPUT_FILE, index=False)
    size_kb = Path(OUTPUT_FILE).stat().st_size / 1e3
    print(
        f"  Saved {len(features):,} rows -> {OUTPUT_FILE} ({size_kb:.0f} KB) "
        f"in {time.monotonic() - t0:.1f}s"
    )

    print(f"\n{'-' * 60}")
    print("  Last 6 rows:")
    print(features.tail(6).to_string(index=False))

    total = time.monotonic() - wall_t0
    mins, secs = divmod(int(total), 60)
    print(f"\n  Total wall time: {mins}m {secs}s")
    print("=" * 60)
