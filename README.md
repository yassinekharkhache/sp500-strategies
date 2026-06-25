# SP500 Strategy – Machine Learning Backtesting

## Overview

A quantitative trading strategy that uses machine learning to generate a signal for beating the SP500 index.

## Project Structure

```
project
├── data
│   ├── HistoricalData.csv          ← SP500 index OHLC (user-provided)
│   └── all_stocks_5yr.csv          ← SP500 constituents OHLCV (user-provided)
├── requirements.txt
├── README.md
├── results
│   ├── cross-validation
│   │   ├── blocking_time_series_split.png
│   │   ├── metric_train.csv
│   │   ├── metric_train.png
│   │   ├── ml_metrics_train.csv
│   │   └── top_10_feature_importance.csv
│   ├── selected-model
│   │   ├── ml_signal.csv
│   │   ├── selected_model.pkl
│   │   └── selected_model.txt
│   └── strategy
│       ├── report.md
│       ├── results.csv
│       └── strategy.png
└── scripts
    ├── features_engineering.py
    ├── gridsearch.py
    ├── model_selection.py
    ├── create_signal.py
    └── strategy.py
```

## Setup

go to repo root and type:
```bash
python3 -m venv venv
source ./venv/bin/activate
pip install -r requirements.txt
```

Place the data files in the `data/` folder.

## Execution Order

```bash
# 1. Build the dataset (features + target)
python scripts/features_engineering.py

# 2. Grid search + CV metrics + CV plot
python scripts/gridsearch.py

# 3. Select model, generate train-set signal fold-by-fold
python scripts/model_selection.py

# 4. Extend signal to test set
python scripts/create_signal.py

# 5. Backtest the strategy
python scripts/strategy.py
```

## Key Design Decisions

### No-Leakage Schema
| Index | Features | Target |
|-------|----------|--------|
| Day D | Features until D 23:59pm | sign(return(D+1, D+2)) |

### Features
- **Bollinger Bands** (window=20): bb_upper, bb_middle, bb_lower, bb_width, bb_pband
- **RSI** (window=14)
- **MACD** (12/26/9): macd, macd_signal, macd_diff

### Cross-Validation
Blocking Time Series Split with 10 folds. Each train block > 2 years. No overlap with test set.

### Strategy
Long-only binary: invest $1/day equally in stocks with signal > 0.5. Binary signal multiplied by return(D+1, D+2).
