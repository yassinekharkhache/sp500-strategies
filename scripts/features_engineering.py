import pandas as pd
import numpy as np
import os
import ta

FEATURE_COLS = [
    "bb_upper", "bb_middle", "bb_lower", "bb_width", "bb_pband",
    "rsi",
    "macd", "macd_signal", "macd_diff",
]

def compute_features_single(dataframe: pd.DataFrame) -> pd.DataFrame:
    df = dataframe.copy()
    close = df["close"]

    bb = ta.volatility.BollingerBands(close=close, window=20, window_dev=2, fillna=False)
    df["bb_upper"]   = bb.bollinger_hband()
    df["bb_middle"]  = bb.bollinger_mavg()
    df["bb_lower"]   = bb.bollinger_lband()
    df["bb_width"]   = bb.bollinger_wband()
    df["bb_pband"]   = bb.bollinger_pband()

    rsi = ta.momentum.RSIIndicator(close=close, window=14, fillna=False)
    df["rsi"] = rsi.rsi()

    macd = ta.trend.MACD(close=close, window_fast=12, window_slow=26,
                         window_sign=9, fillna=False)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"]   = macd.macd_diff()

    return df


def build_feature(stocks_path: str) -> pd.DataFrame:
    stocks = pd.read_csv(stocks_path, parse_dates=["date"])
    stocks = stocks.sort_values(["Name","date"]).reset_index(drop=True)
    # ── 3. Feature engineering per ticker ────────────────────────────────
    records = []
    for ticker, grp in stocks.groupby("Name"):
        grp = grp.set_index("date").sort_index()
        grp = compute_features_single(grp)
        raw_return = grp["close"].pct_change()
        future_return = raw_return.shift(-1)
        grp["target"] = np.sign(future_return)
        grp["ticker"] = ticker
        records.append(grp)

    
    full = pd.concat(records)
    full = full.dropna(subset=["target"])
    full = full.reset_index().set_index(["ticker", "date"]).sort_index()
    keep = [c for c in FEATURE_COLS if c in full.columns] + ["target"]
    full = full[keep]
    full.dropna(inplace=True)
    return full

def load_paths():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stocks_path = os.path.join(base, "data", "all_stocks_5yr.csv")
    index_path  = os.path.join(base, "data", "HistoricalPrices.csv")
    return stocks_path, index_path

if __name__ == "__main__":
    stocks_path, index_path = load_paths()
    df = build_feature(stocks_path)
    print("Dataset built with shape:", df.shape)
    print("Dataset built with columns:", df.columns.tolist())
