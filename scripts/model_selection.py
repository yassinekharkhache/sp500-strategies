
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from features_engineering import build_feature, load_paths, FEATURE_COLS
from gridsearch import blocking_time_series_split, run_gridsearch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import os, warnings
import pandas as pd
import numpy as np
import joblib

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEL_DIR   = os.path.join(BASE, "results", "selected-model")
os.makedirs(SEL_DIR, exist_ok=True)

N_FOLDS = 10


# Build Pipeline
def build_pipeline(params: dict) -> Pipeline:
    model_name = params.get("model", "rf")
    if model_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", None),
            random_state=42, n_jobs=-1
        )
    elif model_name == "lr":
        clf = LogisticRegression(C=params.get("C", 1.0),
                                  max_iter=1000, random_state=42)
    elif model_name == "gb":
        clf = GradientBoostingClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 3),
            learning_rate=params.get("learning_rate", 0.1),
            random_state=42
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     clf),
    ])


# Main
if __name__ == "__main__":
    # ── Load data ─────────────────────────────────────────────────────────
    print("Loading dataset …")
    stocks_path, index_path = load_paths()
    df = build_feature(stocks_path)

    dates = df.index.get_level_values("date")
    df_train = df[dates < "2017-01-01"].copy()

    # ── Blocking CV splits ────────────────────────────────────────────────
    unique_train_dates = np.sort(df_train.index.get_level_values("date").unique())
    splits = blocking_time_series_split(unique_train_dates, n_splits=N_FOLDS)
    dates_train = df_train.index.get_level_values("date").values


    # ── Load best hyperparameters ─────────────────────────────────────────
    best_params = run_gridsearch(df_train, splits)
    # ── Generate ML signal fold-by-fold ──────────────────────────────────
    # Train on fold-k train block, predict on fold-k validation block.
    # The pipeline is NOT trained once globally.
    signal_records = []

    for fold_idx, (train_dates, val_dates) in enumerate(splits):
        mask_tr = np.isin(dates_train, train_dates)
        mask_v  = np.isin(dates_train, val_dates)

        X_tr = df_train.loc[mask_tr, FEATURE_COLS]
        y_tr = df_train.loc[mask_tr, "target"].map({-1: 0, 0: 0, 1: 1})

        X_v  = df_train.loc[mask_v, FEATURE_COLS]

        pipe = build_pipeline(best_params)
        pipe.fit(X_tr, y_tr)

        prob_v = pipe.predict_proba(X_v)[:, 1]
        val_idx = df_train.index[mask_v]

        ticker_values = val_idx.get_level_values("ticker")
        date_values = val_idx.get_level_values("date")

        for t, d, prob in zip(ticker_values, date_values, prob_v):
            signal_records.append({"date": d,"ticker": t, "ml_signal": prob})


        print(f"  Fold {fold_idx+1}: trained on {mask_tr.sum()} rows, "
              f"predicted {mask_v.sum()} rows")

    signal_df = pd.DataFrame(signal_records).set_index(["date", "ticker"]).sort_index()

    print(f"ML signal shape: {signal_df.shape}")

    sig_path = os.path.join(SEL_DIR, "ml_signal.csv")
    signal_df.to_csv(sig_path)
    print(f"Saved → {sig_path}")

    # ── Train final model on full train set and save ──────────────────────
    X_full = df_train[FEATURE_COLS]
    y_full = df_train["target"].map({-1: 0, 0: 0, 1: 1})
    final_pipe = build_pipeline(best_params)
    final_pipe.fit(X_full, y_full)

    pkl_path = os.path.join(SEL_DIR, "selected_model.pkl")
    joblib.dump(final_pipe, pkl_path)
    print(f"Saved → {pkl_path}")

    # Save pipeline text description
    txt_path = os.path.join(SEL_DIR, "selected_model.txt")
    with open(txt_path, "w") as f:
        f.write("Selected Model Pipeline\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Hyperparameters: {best_params}\n\n")
        f.write("Steps:\n")
        for name, step in final_pipe.steps:
            f.write(f"  {name}: {step}\n")
    print(f"Saved → {txt_path}")

    print("model_selection.py complete.")

