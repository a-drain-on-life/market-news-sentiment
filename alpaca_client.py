import asyncio
import time as _time
from datetime import datetime

from aiohttp_retry import ExponentialRetry, RetryClient
from dateutil.relativedelta import relativedelta
from tqdm.asyncio import tqdm

from config import (
    ALPACA_API_KEY,
    ALPACA_API_SECRET,
    ALPACA_NEWS_URL,
    ALPACA_RATE_LIMIT,
    SYMBOLS,
)


class _RateLimiter:
    """Token-bucket rate limiter for async code."""

    def __init__(self, rate_per_minute: int):
        self._interval = 60.0 / rate_per_minute
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def acquire(self):
        async with self._lock:
            now = asyncio.get_event_loop().time()
            wait = self._interval - (now - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = asyncio.get_event_loop().time()


def _headers() -> dict[str, str]:
    if not ALPACA_API_KEY or not ALPACA_API_SECRET:
        raise RuntimeError(
            "Missing Alpaca credentials. Set ALPACA_API_KEY and "
            "ALPACA_API_SECRET in a local .env file."
        )

    return {
        "APCA-API-KEY-ID": ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_API_SECRET,
    }


async def _fetch_window(
    client: RetryClient,
    limiter: _RateLimiter,
    headers: dict[str, str],
    start: str,
    end: str,
) -> list[dict]:
    """Fetch all paginated news articles for a single time window."""
    params = {
        "symbols": ",".join(SYMBOLS),
        "start": start,
        "end": end,
        "limit": 50,
        "sort": "asc",
    }
    articles: list[dict] = []
    page_token: str | None = None

    while True:
        if page_token:
            params["page_token"] = page_token

        await limiter.acquire()
        async with client.get(ALPACA_NEWS_URL, headers=headers, params=params) as resp:
            if resp.status == 429:
                print("  [rate-limit] 429 received - backing off 5 s ...")
                await asyncio.sleep(5)
                continue
            resp.raise_for_status()
            data = await resp.json()

        batch = data.get("news", [])
        articles.extend(batch)
        page_token = data.get("next_page_token")
        if not page_token:
            break

    return articles


def _month_ranges(start_date: str, end_date: str) -> list[tuple[str, str]]:
    if "T" in start_date or "T" in end_date:
        return [(start_date, end_date)]

    cur = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    ranges: list[tuple[str, str]] = []
    while cur <= end:
        nxt = cur + relativedelta(months=1)
        ranges.append(
            (
                cur.strftime("%Y-%m-%dT00:00:00Z"),
                nxt.strftime("%Y-%m-%dT00:00:00Z"),
            )
        )
        cur = nxt
    return ranges


async def fetch_news(start_date: str, end_date: str) -> list[dict]:
    """
    Fetch and deduplicate all news articles for SYMBOLS between start_date and
    end_date. Returns a list of raw Alpaca article dicts.
    """
    headers = _headers()
    months = _month_ranges(start_date, end_date)
    limiter = _RateLimiter(ALPACA_RATE_LIMIT)
    semaphore = asyncio.Semaphore(4)
    retry_opts = ExponentialRetry(attempts=5, start_timeout=1.0, factor=2.0)

    print(f"  Symbols  : {', '.join(SYMBOLS)}")
    print(f"  Months   : {len(months)}  ({start_date} -> {end_date})")
    print(f"  Rate limit: {ALPACA_RATE_LIMIT} req/min  |  concurrency: 4 months")

    t0 = _time.monotonic()
    months_done = 0
    raw_total = 0

    async def fetch_with_sem(s: str, e: str) -> list[dict]:
        nonlocal months_done, raw_total
        async with semaphore:
            result = await _fetch_window(client, limiter, headers, s, e)
            months_done += 1
            raw_total += len(result)
            label = s[:7]
            elapsed = _time.monotonic() - t0
            print(
                f"  [{months_done:>3}/{len(months)}] {label}  "
                f"{len(result):>5} articles  |  running total {raw_total:,}  "
                f"({elapsed:.0f}s elapsed)",
                flush=True,
            )
            return result

    all_articles: list[dict] = []
    seen_ids: set = set()
    dupes = 0

    async with RetryClient(retry_options=retry_opts) as client:
        tasks = [asyncio.create_task(fetch_with_sem(s, e)) for s, e in months]
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Fetching months"):
            batch = await coro
            for article in batch:
                article_id = article.get("id")
                if article_id not in seen_ids:
                    seen_ids.add(article_id)
                    all_articles.append(article)
                else:
                    dupes += 1

    elapsed = _time.monotonic() - t0
    print(
        f"\n  Fetch complete: {len(all_articles):,} unique articles "
        f"({dupes:,} duplicates removed) in {elapsed:.1f}s"
    )
    return all_articles


def articles_to_records(articles: list[dict]) -> list[dict]:
    """Flatten raw Alpaca articles to the minimal fields we need."""
    return [
        {
            "id": article["id"],
            "published_at": article["created_at"],
            "headline": article.get("headline", ""),
        }
        for article in articles
    ]
