import numpy as np
import pandas as pd


def make_features(price_df: pd.DataFrame):
    """
    Build feature matrix X, binary target y (1 if next-day return > 0),
    and next-day returns series for backtesting.
    """
    df = price_df.copy()

    # Use adjusted close if available
    if "Adj Close" in df.columns:
        close = df["Adj Close"]
    else:
        close = df["Close"]

    df["return"] = close.pct_change()

    # Moving averages
    df["ma_5"] = close.rolling(window=5).mean()
    df["ma_10"] = close.rolling(window=10).mean()
    df["ma_20"] = close.rolling(window=20).mean()
    df["ma_50"] = close.rolling(window=50).mean()

    # Volatility (rolling std of returns)
    df["vol_10"] = df["return"].rolling(window=10).std()

    # Gap: today open vs yesterday close
    if "Open" in df.columns:
        df["gap"] = (df["Open"] - close.shift(1)) / close.shift(1)

    # Ratios between MAs
    df["ma5_over_ma20"] = df["ma_5"] / df["ma_20"] - 1.0
    df["ma10_over_ma50"] = df["ma_10"] / df["ma_50"] - 1.0

    # Target: next-day direction
    df["next_return"] = df["return"].shift(-1)
    df["target"] = (df["next_return"] > 0).astype(int)

    # Drop rows with NaNs introduced by rolling/shift
    df = df.dropna().copy()

    feature_cols = [
        "return",
        "ma_5",
        "ma_10",
        "ma_20",
        "ma_50",
        "vol_10",
        "gap",
        "ma5_over_ma20",
        "ma10_over_ma50",
    ]

    X = df[feature_cols]
    y = df["target"]
    next_returns = df["next_return"]

    return X, y, next_returns, df

