import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import ParameterGrid
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from features_engineering import build_feature, load_paths, FEATURE_COLS
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

warnings.filterwarnings("ignore")

# Paths
BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CV_DIR = os.path.join(BASE, "results", "cross-validation")

os.makedirs(CV_DIR, exist_ok=True)

N_FOLDS = 10


def blocking_time_series_split(dates: np.ndarray, n_splits: int = 10):
    first_fold_size = 524
    n = len(dates) - (first_fold_size+41)
    print("number of days: ", n)
    block_size = (n // (n_splits))
    print("block size: ",block_size)
    splits = []

    splits.append((dates[:first_fold_size],dates[first_fold_size:(first_fold_size+41)]))
    
    count_train_dates = first_fold_size
    count_validation_dates = 41
    for i in range(n_splits):
      count_train_dates += block_size;
      count_validation_dates += block_size;
      train_start = (i * block_size)
      train_end = train_start + block_size
      val_start = train_end
      val_end = val_start + block_size
      if val_end > n:
          break
      train_dates = dates[train_start+first_fold_size:train_end+first_fold_size]
      val_dates = dates[val_start+(first_fold_size):val_end+(first_fold_size)]
      splits.append((train_dates, val_dates))
      
    print(count_train_dates)
    print(count_validation_dates)
    return splits




# Visualise Blocking CV
def plot_blocking_cv(splits, unique_dates, title="BlockingTimeSeriesSplit"):
    """
    Matches reference: staircase windows at actual sample-index positions.
    X-axis = sample index (0 … total unique dates in train set).
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    n_folds = len(splits)
    total   = len(unique_dates)
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}

    for fold_idx, (train_dates, val_dates) in enumerate(splits):
        y           = fold_idx
        train_start = date_to_idx[train_dates[0]]
        train_len   = len(train_dates)
        val_start   = date_to_idx[val_dates[0]]
        val_len     = len(val_dates)

        ax.barh(y, train_len, left=train_start,
                color="#6c8ebf", edgecolor="white", height=0.5,
                label="Train" if fold_idx == 0 else "")
        ax.barh(y, val_len, left=val_start,
                color="#c0765a", edgecolor="white", height=0.5,
                label="Validation" if fold_idx == 0 else "")

    ax.set_yticks(range(n_folds))
    ax.set_yticklabels(list(range(n_folds)))
    ax.set_xlabel("Sample index")
    ax.set_ylabel("CV iteration")
    ax.set_xlim(0, total)
    ax.set_title(title, fontsize=14, fontweight="bold")
    train_patch = mpatches.Patch(color="#6c8ebf", label="Train")
    val_patch   = mpatches.Patch(color="#c0765a", label="Validation")
    ax.legend(handles=[train_patch, val_patch], loc="lower right")
    plt.tight_layout()
    out = os.path.join(CV_DIR, "blocking_time_series_split.png")
    plt.savefig(out, dpi=120)
    plt.close()

def build_pipeline(params: dict) -> Pipeline:
    model_name = params.get("model")
    print("model name", model_name)
    print("params", params)

    if model_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", None),
            random_state=42, n_jobs=-1
        )
    elif model_name == "lr":
        clf = LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=1000, random_state=42
        )
    elif model_name == "gb":
        clf = GradientBoostingClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 3),
            learning_rate=params.get("learning_rate", 0.1),
            random_state=42
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("pca",     PCA(n_components=9)),
        ("clf",     clf),
    ])
    return pipe

def get_feature_importance(pipe: Pipeline, feature_cols) -> pd.Series:
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        imp = np.abs(clf.coef_[0])
    else:
        imp = np.zeros(len(feature_cols))
    return pd.Series(imp, index=feature_cols)

# Grid Search
def run_gridsearch(df_train: pd.DataFrame, splits):
    """
    For each parameter combination, evaluate on all folds.
    Return the best params by mean validation AUC.
    """
    param_grid = [
        {"model": ["rf"],
         "n_estimators": [100, 200, 300],
         "max_depth": [5, 7, 10]},
        {"model": ["lr"],
         "C": [0.01, 0.1, 1.0, 0.5, 2.0, 5.0]},
    ]

    dates_train = df_train.index.get_level_values("date").values

    best_score = -np.inf
    best_params = None

    for params in ParameterGrid(param_grid):
        fold_scores = []
        for train_dates, val_dates in splits:
            mask_train = np.isin(dates_train, train_dates)
            mask_val   = np.isin(dates_train, val_dates)

            X_tr = df_train.loc[mask_train, FEATURE_COLS]
            y_tr = df_train.loc[mask_train, "target"].map({-1: 0, 0: 0, 1: 1})
            X_v  = df_train.loc[mask_val,   FEATURE_COLS]
            y_v  = df_train.loc[mask_val,   "target"].map({-1: 0, 0: 0, 1: 1})

            pipe = build_pipeline(params)
            pipe.fit(X_tr, y_tr)

            prob_v = pipe.predict_proba(X_v)[:, 1]
            auc = roc_auc_score(y_v, prob_v) if len(np.unique(y_v)) > 1 else 0.5
            fold_scores.append(auc)

        mean_auc = np.mean(fold_scores) if fold_scores else 0.0

        if mean_auc > best_score:
            best_score  = mean_auc
            best_params = params

    print(f"Best params: {best_params}  |  Val AUC: {best_score:.4f}")
    return best_params

# Collect metrics for all folds
def collect_metrics(df_train: pd.DataFrame, splits, params: dict):
    dates_train = df_train.index.get_level_values("date").values
    records   = []
    feat_rows = []

    for fold_idx, (train_dates, val_dates) in enumerate(splits):
        mask_train = np.isin(dates_train, train_dates)
        mask_val   = np.isin(dates_train, val_dates)

        X_tr = df_train.loc[mask_train, FEATURE_COLS]
        y_tr = df_train.loc[mask_train, "target"].map({-1: 0, 0: 0, 1: 1})
        X_v  = df_train.loc[mask_val,   FEATURE_COLS]
        y_v  = df_train.loc[mask_val,   "target"].map({-1: 0, 0: 0, 1: 1})

        pipe = build_pipeline(params)
        pipe.fit(X_tr, y_tr)

        for split_name, X_, y_ in [("train", X_tr, y_tr), ("validation", X_v, y_v)]:
            prob   = pipe.predict_proba(X_)[:, 1]
            pred   = pipe.predict(X_)
            auc    = roc_auc_score(y_, prob)   if len(np.unique(y_)) > 1 else 0.5
            acc    = accuracy_score(y_, pred)
            ll     = log_loss(y_, prob)         if len(np.unique(y_)) > 1 else np.nan
            records.append({
                "fold":     fold_idx + 1,
                "set":      split_name,
                "AUC":      round(auc, 4),
                "Accuracy": round(acc, 4),
                "LogLoss":  round(ll, 4) if not np.isnan(ll) else np.nan,
            })

        # Feature importance
        fi = get_feature_importance(pipe, FEATURE_COLS).sort_values(ascending=False).head(10)
        fi_row = {"fold": fold_idx + 1}
        for rank, (feat, val) in enumerate(fi.items(), 1):
            fi_row[f"feature_{rank}"] = feat
            fi_row[f"importance_{rank}"] = round(val, 6)
        feat_rows.append(fi_row)

    metrics_df = pd.DataFrame(records).set_index(["fold", "set"])
    feat_df    = pd.DataFrame(feat_rows).set_index("fold")
    return metrics_df, feat_df


if __name__ == "__main__":
    print("Loading dataset …")
    stocks_path, index_path = load_paths()
    df = build_feature(stocks_path)

    #  Train / test split 
    dates = df.index.get_level_values("date")

    df_train = df[dates < "2017-01-01"].copy()

    #  Blocking CV splits (on unique training dates)
    unique_train_dates = np.sort(df_train.index.get_level_values("date").unique())
    splits = blocking_time_series_split(unique_train_dates, n_splits=N_FOLDS)

    # Verify: last train fold must not overlap test set
    last_train_dates = splits[-1][0]
    assert last_train_dates.max() < pd.Timestamp("2017-01-01"), \
        "Last fold bleeds into test set!"

    #  Plot Blocking CV (Visualisation)
    plot_blocking_cv(splits, unique_train_dates)

    #  Grid search
    print("Running grid search …")
    best_params = run_gridsearch(df_train, splits)

    #  Collect metric
    print("Collecting fold metrics …")
    metrics_df, feat_df = collect_metrics(df_train, splits, best_params)

    # Save metrics
    ml_path = os.path.join(CV_DIR, "ml_metrics_train.csv")
    metrics_df.to_csv(ml_path)
    print(f"Saved → {ml_path}")

    mt_path = os.path.join(CV_DIR, "metric_train.csv")
    metrics_df.to_csv(mt_path)
    print(f"Saved → {mt_path}")

    fi_path = os.path.join(CV_DIR, "top_10_feature_importance.csv")
    feat_df.to_csv(fi_path)
    print(f"Saved → {fi_path}")


    fig, ax = plt.subplots(figsize=(10, 5))

    folds = metrics_df.index.get_level_values("fold").unique().sort_values()
    train_aucs = metrics_df.xs("train", level="set")["AUC"].reindex(folds)
    val_aucs   = metrics_df.xs("validation", level="set")["AUC"].reindex(folds)
    
    x = np.arange(len(folds))
    width = 0.35
    
    ax.bar(x - width/2, train_aucs, width,
           label="Train AUC", color="steelblue")
    ax.bar(x + width/2, val_aucs, width,
           label="Validation AUC", color="darkorange")
    
    ax.axhline(0.5, color="grey", linestyle="--",
               linewidth=0.8, label="Random baseline")
    
    ax.set_xlabel("Fold")
    ax.set_ylabel("AUC")
    ax.set_title("AUC per Fold – Blocking Time Series Split")
    
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    
    ax.legend()
    
    plt.tight_layout()
    
    png_path = os.path.join(CV_DIR, "metric_train.png")
    plt.savefig(png_path, dpi=120)
    plt.close()
    print("gridsearch.py complete.")