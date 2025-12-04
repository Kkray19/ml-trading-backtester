import pandas as pd
import yfinance as yf
from .config import DATA_DIR, TICKER, START_DATE, END_DATE

CSV_PATH = DATA_DIR / f"{TICKER}_daily.csv"


def download_price_data():
    """Download daily OHLCV data for the configured ticker and save to CSV."""
    print(f"Downloading {TICKER} data from Yahoo Finance...")
    df = yf.download(TICKER, start=START_DATE, end=END_DATE)
    df.to_csv(CSV_PATH)
    print(f"Saved data to {CSV_PATH}")
    return df


def load_price_data():
    """Load price data from CSV, downloading if needed."""
    if not CSV_PATH.exists():
        df = download_price_data()
    else:
        df = pd.read_csv(CSV_PATH, index_col=0, parse_dates=True)
    return df

