import os, warnings
import numpy as np
import pandas as pd
import matplotlib

from features_engineering import build_feature, load_paths
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIG_PATH = os.path.join(BASE, "results", "selected-model", "ml_signal.csv")
SEL_TXT  = os.path.join(BASE, "results", "selected-model", "selected_model.txt")
STR_DIR  = os.path.join(BASE, "results", "strategy")
os.makedirs(STR_DIR, exist_ok=True)

TEST_START = pd.Timestamp("2017-01-01")


def max_drawdown(cum_pnl: pd.Series) -> float:
    rolling_max = cum_pnl.cummax()
    drawdown = cum_pnl - rolling_max
    return float(drawdown.min())


def sharpe_ratio(daily_returns: pd.Series, risk_free: float = 0.0) -> float:
    excess = daily_returns - risk_free / 252
    if excess.std() == 0:
        return 0.0
    return float(np.sqrt(252) * excess.mean() / excess.std())

def plot_pnl(cum_sp500: pd.Series, cum_strategy: pd.Series):
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(cum_strategy.index, cum_strategy.values,
            label="Strategy PnL", color="steelblue", linewidth=1.5)
    ax.plot(cum_sp500.index, cum_sp500.values,
            label="SP500 PnL",    color="darkorange", linewidth=1.5, linestyle="--")

    # Train / test separator
    ax.axvline(TEST_START, color="red", linestyle=":", linewidth=1.5,
               label="Train | Test")

    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative PnL ($)")
    ax.set_title("Strategy vs SP500 – Cumulative PnL")
    ax.legend()
    plt.tight_layout()
    png_path = os.path.join(STR_DIR, "strategy.png")
    plt.savefig(png_path, dpi=120)
    plt.close()
    print(f"Saved → {png_path}")


def metrics(pnl_series, label):
        cum = pnl_series.cumsum()
        total_pnl = float(cum.iloc[-1]) if len(cum) else np.nan
        mdd       = max_drawdown(cum) if len(cum) else np.nan
        sr        = sharpe_ratio(pnl_series) if len(pnl_series) else np.nan
        return {
            "set":           label,
            "Total PnL":     round(total_pnl, 4),
            "Max Drawdown":  round(mdd, 4),
            "Sharpe Ratio":  round(sr, 4),
        }

if __name__ == "__main__":
    print("Loading ML signal …")
    signal = pd.read_csv(SIG_PATH, parse_dates=["date"])
    signal = signal.set_index(["ticker","date"]).sort_index()
    # filp indexes to match returns_df
    signal = signal.reorder_levels(["date", "ticker"]).sort_index()
    signal = signal.drop_duplicates()


    print("Loading dataset …")
    stocks_path, index_path = load_paths()

    # return(D+1, D+2) on row D is already encoded in the target construction.
    # Re-derive the actual signed return (not sign) for PnL calculation.
    # For each ticker: daily_return = close.pct_change() shifted by -1
    # to align with signal convention.
    return_records = []

    stocks_raw = pd.read_csv(stocks_path, parse_dates=["date"])
    stocks_raw.columns = [c.lower().strip() for c in stocks_raw.columns]

    for ticker, grp in stocks_raw.groupby("name"):
        grp = grp.set_index("date").sort_index()
        raw_ret = grp["close"].pct_change()          # return(D, D+1) on row D
        future_ret = raw_ret.shift(-1)               # return(D+1, D+2) on row D
        for date, val in future_ret.items():
            return_records.append({"date": date, "ticker": ticker,"future_return": val})


    returns_df = pd.DataFrame(return_records).set_index(["date", "ticker"]).sort_index()
    returns_df = returns_df.drop_duplicates()
    returns_df = returns_df.dropna(subset=["future_return"])
    
    # ── Merge signal with returns
    combined = signal.join(returns_df, how="inner")
    # print(combined)
    combined = combined.dropna(subset=["ml_signal", "future_return"])

    # ── Binary long-only strategy
    # Signal on day D > 0.5 → take long position; return is from D+1 → D+2
    combined["binary_signal"] = (combined["ml_signal"] > 0.5).astype(float)

    # Daily: how many stocks are "long" on each day?
    daily_long_count = combined.groupby("date")["binary_signal"].sum()
    # Multiply binary signal by future return; divide by count → equal weight $1
    combined["weight"] = combined["binary_signal"] / combined.index.get_level_values("date").map(
        lambda d: max(daily_long_count.get(d, 1), 1)
    )

    # Strategy daily PnL = weight * future_return  (summed over tickers per day)
    combined["strategy_daily_pnl"] = combined["weight"] * combined["future_return"]
    daily_strategy_pnl = combined.groupby("date")["strategy_daily_pnl"].sum()
    
    # $1 invested in SP500 each day
    try:
        idx_df = pd.read_csv(index_path, parse_dates=["Date"])
        idx_df = idx_df.set_index("Date").sort_index()
        print(f"Loaded index data: {index_path}")
        close_col = [c for c in idx_df.columns if "close" in c.lower()]
        print(f"Identified close column(s) in index data: {close_col}")
        if close_col:
            sp500_ret = idx_df[close_col[0]].pct_change().rename("sp500_return")
            # Align to strategy dates
            sp500_ret = sp500_ret.reindex(daily_strategy_pnl.index).fillna(0)
        else:
            sp500_ret = pd.Series(0, index=daily_strategy_pnl.index)
    except Exception:
        print("Error loading SP500 returns, defaulting to zero returns.")
        sp500_ret = pd.Series(0, index=daily_strategy_pnl.index)

    # ── Cumulative PnL ────────────────────────────────────────────────────
    cum_strategy = daily_strategy_pnl.cumsum()
    cum_sp500    = sp500_ret.cumsum()
    print(f"{cum_sp500}")

    # ── Split train / test for metrics ────────────────────────────────────
    mask_train = daily_strategy_pnl.index < TEST_START
    mask_test  = daily_strategy_pnl.index >= TEST_START
    
    

    train_metrics = metrics(daily_strategy_pnl[mask_train], "train")
    test_metrics  = metrics(daily_strategy_pnl[mask_test],  "test")

    results_df = pd.DataFrame([train_metrics, test_metrics]).set_index("set")
    results_csv = os.path.join(STR_DIR, "results.csv")
    results_df.to_csv(results_csv)
    print(f"Saved → {results_csv}")
    print(results_df)

    plot_pnl(cum_sp500, cum_strategy)


    # ── Read model description for report ────────────────────────────────
    model_desc = ""
    if os.path.exists(SEL_TXT):
        with open(SEL_TXT) as f:
            model_desc = f.read()


    print("strategy.py complete.")

