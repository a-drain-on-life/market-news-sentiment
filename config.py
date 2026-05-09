import os
from datetime import date

from dotenv import load_dotenv

load_dotenv()

ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_API_SECRET = os.getenv("ALPACA_API_SECRET")
ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"

# Broad market proxies: covers ETFs, macro instruments, and mega-caps that
# market-moving news (Fed, GDP, trade war, geopolitical) gets tagged to.
SYMBOLS = [
    # Broad index ETFs
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "VTI",
    # Macro / rate / vol instruments
    "TLT",
    "GLD",
    "VXX",
    "UUP",
    "USO",
    # Sector ETFs
    "XLF",
    "XLE",
    "XLK",
    # Mega-caps (top SPY weights; macro news gets tagged here)
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "META",
    "GOOGL",
    "TSLA",
]

# ET snapshot times and prior-close anchor
SNAPSHOT_TIMES = ["09:30", "09:45", "10:00"]
PREV_CLOSE_TIME = "16:00"
TIMEZONE = "America/New_York"

HISTORICAL_START = os.getenv("HISTORICAL_START", "2016-01-01")
HISTORICAL_END = os.getenv("HISTORICAL_END", date.today().isoformat())

# Intermediate checkpoints so you never re-fetch or re-infer after a crash.
RAW_HEADLINES_FILE = "raw_headlines.parquet"
SENTIMENT_SCORES_FILE = "headline_sentiments.parquet"
OUTPUT_FILE = "sentiment_features.csv"

MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 128  # safe for 4070 8 GB VRAM with FP16

# Stay just under Alpaca's 200 req/min hard limit.
ALPACA_RATE_LIMIT = 180
