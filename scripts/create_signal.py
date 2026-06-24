import os, warnings
import numpy as np
import pandas as pd
import joblib
from features_engineering import build_feature, load_paths, FEATURE_COLS 

warnings.filterwarnings("ignore")

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEL_DIR = os.path.join(BASE, "results", "selected-model")
SIG_PATH = os.path.join(SEL_DIR, "ml_signal.csv")
MODEL_PATH = os.path.join(SEL_DIR, "selected_model.pkl")



if __name__ == "__main__":
    print("Loading dataset …")
    stocks_path, index_path = load_paths()
    df = build_feature(stocks_path)

    dates     = df.index.get_level_values("date")
    df_test   = df[dates >= "2017-01-01"].copy()

    pipe = joblib.load(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")

    X_test = df_test[FEATURE_COLS]
    x = pipe.predict_proba(X_test)
    prob_test = x[:, 1]

    signal_test = pd.DataFrame(
        {"ml_signal": prob_test},
        index=df_test.index
    )

    signal_train = pd.read_csv(SIG_PATH, parse_dates=["date"])
    signal_train.set_index([ "ticker","date"], inplace=True)
    signal_train.sort_index(inplace=True)

    signal_full = pd.concat([signal_train, signal_test]).sort_index()
    print(f"Full signal shape: {signal_full.columns}  {signal_full.shape}")
    print(f"Full signal head:\n{signal_full.head()}")
    signal_full.to_csv(SIG_PATH)
    print(f"Full signal saved → {SIG_PATH}  shape: {signal_full.shape}")


