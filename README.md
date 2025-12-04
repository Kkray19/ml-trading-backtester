````markdown
# ML Trading Backtester (SPY)

End-to-end machine learning backtester for a simple long/cash strategy on SPY. The goal is to demonstrate how to combine feature engineering, time-aware model training, and a realistic (if simple) backtest comparing an ML-driven strategy to buy-and-hold.

## Tech Stack

- Python  
- pandas, NumPy  
- scikit-learn  
- yfinance (price data)  
- matplotlib  
- Jupyter Notebook (optional for EDA)  

## Data

- **Ticker:** SPY (S&P 500 ETF)  
- **Source:** Yahoo Finance via `yfinance`  
- **Frequency:** Daily OHLCV  
- **History:** From 2010-01-01 to latest available (configurable)  

Price data is downloaded automatically on first run and stored as:

```text
data/SPY_daily.csv
````

## Features & Target

Given daily prices, the pipeline builds:

* Daily return (`return`)
* Moving averages: 5, 10, 20, 50 days
* Rolling 10-day volatility of returns (`vol_10`)
* Gap: today’s open vs yesterday’s close (`gap`)
* Ratios:

  * `ma5_over_ma20`  = MA(5) / MA(20) − 1
  * `ma10_over_ma50` = MA(10) / MA(50) − 1

**Target:**

* Binary label `target`

  * `1` if next day’s return > 0
  * `0` otherwise

We also keep `next_return` for backtesting.

## Model & Train/Test Split

* Model: `LogisticRegression` (scikit-learn) wrapped in a `Pipeline` with `StandardScaler`
* Train/test split is **time-based**:

  * First 70% of samples → train
  * Last 30% → test (no shuffling)
* Metrics:

  * Accuracy
  * ROC AUC
  * Full classification report (precision/recall/F1)

## Strategy Logic

On the **test period**:

* Predict `prob_up = P(next_return > 0)` using the trained model
* If `prob_up > threshold` (default `0.55`) → go **long 1x SPY** for the next day
* Else → stay in **cash (0 exposure)**

We then compute:

* Strategy daily returns = `position * next_return`
* Buy & hold daily returns = `next_return` (always long 1x)

From these, we build equity curves and summary metrics.

## Project Structure

```text
ml-trading-backtester/
  data/
    SPY_daily.csv           # downloaded daily price data (not in git)
  figures/
    equity_curve.png        # ML strategy vs buy & hold (test period)
  models/                   # reserved for future model persistence
  notebooks/
    01_eda.ipynb            # optional: EDA & visualization (not required to run)
  src/
    __init__.py
    config.py               # paths, ticker, dates, thresholds
    data.py                 # download & load price data
    features.py             # feature engineering & target creation
    models.py               # time-based train/test split & classifier pipeline
    backtest.py             # orchestrates training + backtest + plotting
  README.md
  requirements.txt
  .gitignore
  venv/                     # local virtual environment (not in git)
```

## How to Run

Clone the repo:

```bash
git clone https://github.com/Kkray19/ml-trading-backtester.git
cd ml-trading-backtester
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the backtest:

```bash
python -m src.backtest
```

This will:

* Download SPY daily data (first run) into `data/SPY_daily.csv`
* Engineer features and time-based train/test split
* Train a logistic regression classifier
* Print a classification report + accuracy and ROC AUC on the test set
* Backtest the ML strategy vs buy-and-hold on the test period
* Save the equity curve plot to `figures/equity_curve.png`

## What I Learned

* How to download and manage historical price data with `yfinance`.
* Building time-series features (returns, moving averages, volatility, gaps).
* Doing **time-aware** train/test splits to avoid look-ahead bias.
* Training and evaluating an ML model to predict next-day direction.
* Turning model probabilities into a simple long/cash trading strategy.
* Backtesting and comparing an ML strategy’s equity curve, CAGR, and max drawdown vs buy-and-hold.
