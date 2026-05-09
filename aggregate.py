from datetime import datetime, time

import pandas as pd
import pandas_market_calendars as mcal
import pytz
from tqdm import tqdm

from config import PREV_CLOSE_TIME, SNAPSHOT_TIMES, TIMEZONE


def _trading_days(start: str, end: str) -> pd.DatetimeIndex:
    nyse = mcal.get_calendar("NYSE")
    return nyse.schedule(start_date=start, end_date=end).index


def build_snapshot_features(scored_df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """
    Aggregate per-headline FinBERT scores into 3 snapshot rows per trading day.

    scored_df must have columns:
        published_at - UTC timezone-aware datetime
        positive, negative, neutral - float [0, 1]

    Each snapshot window is cumulative: prev_close (4 PM ET) -> snapshot_time ET.
    Output columns:
        timestamp, sentiment_score, positive, negative, neutral, headline_count
    """
    et = pytz.timezone(TIMEZONE)
    prev_close_h, prev_close_m = map(int, PREV_CLOSE_TIME.split(":"))

    df = scored_df.copy()
    df["published_et"] = df["published_at"].dt.tz_convert(et)

    trading_days = _trading_days(start, end)
    rows: list[dict] = []
    zero_days = 0

    print(f"  Trading days : {len(trading_days):,}  ({start} -> {end})")
    print(f"  Snapshots/day: {len(SNAPSHOT_TIMES)}  ({', '.join(SNAPSHOT_TIMES)} ET)")
    print(f"  Total rows   : {(len(trading_days) - 1) * len(SNAPSHOT_TIMES):,} expected")

    for idx, day in enumerate(tqdm(trading_days, desc="Aggregating days")):
        if idx == 0:
            continue

        day_date = day.date()
        prev_date = trading_days[idx - 1].date()

        window_start = et.localize(datetime.combine(prev_date, time(prev_close_h, prev_close_m)))
        day_had_news = False

        for snap in SNAPSHOT_TIMES:
            snap_h, snap_m = map(int, snap.split(":"))
            window_end = et.localize(datetime.combine(day_date, time(snap_h, snap_m)))

            mask = (df["published_et"] > window_start) & (df["published_et"] <= window_end)
            window = df.loc[mask]

            if window.empty:
                pos = neg = neu = score = 0.0
                count = 0
            else:
                pos = float(window["positive"].mean())
                neg = float(window["negative"].mean())
                neu = float(window["neutral"].mean())
                score = pos - neg
                count = len(window)
                day_had_news = True

            rows.append(
                {
                    "timestamp": window_end.strftime("%Y-%m-%d %H:%M:%S"),
                    "sentiment_score": round(score, 4),
                    "positive": round(pos, 4),
                    "negative": round(neg, 4),
                    "neutral": round(neu, 4),
                    "headline_count": count,
                }
            )

        if not day_had_news:
            zero_days += 1

    print(
        f"  Days with zero headlines: {zero_days:,} "
        f"({zero_days / max(len(trading_days) - 1, 1) * 100:.1f}%)"
    )

    return pd.DataFrame(rows)
