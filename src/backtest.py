import numpy as np
import matplotlib.pyplot as plt

from .config import FIGURES_DIR, PROB_THRESHOLD
from .data import load_price_data
from .features import make_features
from .models import train_time_split_classifier


def backtest_strategy():
    prices = load_price_data()
    X, y, next_returns, df_all = make_features(prices)

    result = train_time_split_classifier(X, y)

    # Align next-day returns with test period
    n = len(X)
    split_idx = int(n * 0.7)
    next_ret_test = next_returns.iloc[split_idx:]

    # Strategy: long when predicted prob(up) > threshold, else cash
    probs = result.y_proba_test
    positions = (probs > PROB_THRESHOLD).astype(int)  # 1 = long, 0 = flat

    strategy_returns = positions * next_ret_test.values
    buyhold_returns = next_ret_test.values  # always long 1x

    # Convert returns to equity curves
    strat_equity = (1 + strategy_returns).cumprod()
    bh_equity = (1 + buyhold_returns).cumprod()

    dates_test = next_ret_test.index

    # Basic metrics
    def compute_cagr(equity_series):
        total_return = equity_series[-1] - 1
        years = (dates_test[-1] - dates_test[0]).days / 365.25
        if years <= 0:
            return np.nan
        return (equity_series[-1]) ** (1 / years) - 1

    def compute_max_drawdown(equity_series):
        peak = equity_series[0]
        max_dd = 0.0
        for x in equity_series:
            if x > peak:
                peak = x
            dd = (x - peak) / peak
            if dd < max_dd:
                max_dd = dd
        return max_dd

    strat_cagr = compute_cagr(strat_equity)
    bh_cagr = compute_cagr(bh_equity)
    strat_mdd = compute_max_drawdown(strat_equity)
    bh_mdd = compute_max_drawdown(bh_equity)

    print("\n=== Backtest Summary (Test Period) ===")
    print(f"Strategy CAGR: {strat_cagr:.2%}")
    print(f"Buy & Hold CAGR: {bh_cagr:.2%}")
    print(f"Strategy Max Drawdown: {strat_mdd:.2%}")
    print(f"Buy & Hold Max Drawdown: {bh_mdd:.2%}")
    print(f"Threshold for longs: prob(up) > {PROB_THRESHOLD:.2f}")

    # Plot equity curves
    plt.figure(figsize=(10, 6))
    plt.plot(dates_test, strat_equity, label="ML Strategy")
    plt.plot(dates_test, bh_equity, label="Buy & Hold", linestyle="--")
    plt.title("Equity Curve: ML Strategy vs Buy & Hold (Test Period)")
    plt.xlabel("Date")
    plt.ylabel("Equity (starting at 1.0)")
    plt.legend()
    plt.tight_layout()

    equity_path = FIGURES_DIR / "equity_curve.png"
    plt.savefig(equity_path, dpi=150)
    plt.close()

    print(f"Saved equity curve plot to {equity_path}")


def main():
    backtest_strategy()


if __name__ == "__main__":
    main()

