"""
Live scheduler: fires at 9:30, 9:45, and 10:00 AM ET on NYSE trading days.
Appends one row to sentiment_features.csv per snapshot.
"""

import asyncio
import time as _time
from datetime import datetime, time, timedelta

import pandas as pd
import pandas_market_calendars as mcal
import pytz
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from aggregate import build_snapshot_features
from alpaca_client import articles_to_records, fetch_news
from config import OUTPUT_FILE, PREV_CLOSE_TIME, SNAPSHOT_TIMES, TIMEZONE
from sentiment import load_model, run_sentiment

_et = pytz.timezone(TIMEZONE)
_nyse = mcal.get_calendar("NYSE")
_tokenizer = None
_model = None


def _is_trading_day(date: datetime.date) -> bool:
    sched = _nyse.schedule(start_date=str(date), end_date=str(date))
    return not sched.empty


def _prev_trading_day(date: datetime.date) -> datetime.date:
    check = date - timedelta(days=1)
    while True:
        sched = _nyse.schedule(start_date=str(check), end_date=str(check))
        if not sched.empty:
            return check
        check -= timedelta(days=1)


async def _run_snapshot(snap_time: str):
    t0 = _time.monotonic()
    today = datetime.now(_et).date()

    if not _is_trading_day(today):
        print(f"[{snap_time}] {today} is not a NYSE trading day - skipping.")
        return

    prev_close_h, prev_close_m = map(int, PREV_CLOSE_TIME.split(":"))
    prev_day = _prev_trading_day(today)
    snap_h, snap_m = map(int, snap_time.split(":"))

    window_start = _et.localize(datetime.combine(prev_day, time(prev_close_h, prev_close_m)))
    window_end = _et.localize(datetime.combine(today, time(snap_h, snap_m)))

    start_str = window_start.astimezone(pytz.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_str = window_end.astimezone(pytz.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"\n[{snap_time}] Snapshot triggered")
    print(
        f"[{snap_time}]   Window : {window_start.strftime('%Y-%m-%d %H:%M')} ET  ->  "
        f"{window_end.strftime('%Y-%m-%d %H:%M')} ET"
    )
    print(f"[{snap_time}]   Fetching headlines ...", flush=True)

    fetch_t0 = _time.monotonic()
    articles = await fetch_news(start_str, end_str)
    print(f"[{snap_time}]   Fetched {len(articles)} articles in {_time.monotonic() - fetch_t0:.1f}s")

    if not articles:
        print(f"[{snap_time}]   No headlines - writing zero row.")
        _append_empty_row(window_end)
        return

    records = articles_to_records(articles)
    df = pd.DataFrame(records)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)

    print(f"[{snap_time}]   Running FinBERT inference ...", flush=True)
    infer_t0 = _time.monotonic()
    scores = run_sentiment(df["headline"].tolist(), _tokenizer, _model)
    print(f"[{snap_time}]   Inference done in {_time.monotonic() - infer_t0:.1f}s")

    df["positive"] = scores[:, 0]
    df["negative"] = scores[:, 1]
    df["neutral"] = scores[:, 2]

    features = build_snapshot_features(df, str(prev_day), str(today))
    target_ts = window_end.strftime("%Y-%m-%d %H:%M:%S")
    row = features[features["timestamp"] == target_ts]

    _write_row(row)

    score = row["sentiment_score"].values[0]
    pos = row["positive"].values[0]
    neg = row["negative"].values[0]
    neu = row["neutral"].values[0]
    n = row["headline_count"].values[0]
    total = _time.monotonic() - t0

    print(
        f"[{snap_time}]   score={score:+.4f}  pos={pos:.3f}  neg={neg:.3f}  "
        f"neu={neu:.3f}  n={n}  ({total:.1f}s total)"
    )
    print(f"[{snap_time}]   Appended to {OUTPUT_FILE}")


def _append_empty_row(window_end):
    row = pd.DataFrame(
        [
            {
                "timestamp": window_end.strftime("%Y-%m-%d %H:%M:%S"),
                "sentiment_score": 0.0,
                "positive": 0.0,
                "negative": 0.0,
                "neutral": 0.0,
                "headline_count": 0,
            }
        ]
    )
    _write_row(row)


def _write_row(row: pd.DataFrame):
    import os

    write_header = not os.path.exists(OUTPUT_FILE)
    row.to_csv(OUTPUT_FILE, mode="a", index=False, header=write_header)


def _job(snap_time: str):
    asyncio.run(_run_snapshot(snap_time))


def start_scheduler():
    global _tokenizer, _model
    print("Loading FinBERT model for live scheduler ...")
    _tokenizer, _model = load_model()

    scheduler = BlockingScheduler(timezone=_et)

    for snap in SNAPSHOT_TIMES:
        h, m = snap.split(":")
        scheduler.add_job(
            _job,
            trigger=CronTrigger(hour=int(h), minute=int(m), day_of_week="mon-fri", timezone=_et),
            args=[snap],
            id=f"snapshot_{snap}",
            name=f"Sentiment snapshot {snap} ET",
        )
        print(f"  Scheduled snapshot at {snap} ET (Mon-Fri)")

    print("Scheduler running. Press Ctrl+C to stop.")
    scheduler.start()
