# Air Quality Forecasting: XGBoost vs. LSTM vs. GRU

Time-series forecasting of ambient **CO (carbon monoxide) concentration** using the
[UCI Air Quality dataset](https://archive.ics.uci.edu/dataset/360/air+quality) —
comparing a classical gradient-boosted tree baseline against two recurrent deep
learning architectures.

![Model comparison](./model_comparison.png)

## Overview

Hourly air-quality sensor readings (CO, NOx, NO2, benzene, temperature, humidity, etc.)
collected over roughly one year in an Italian city are used to forecast future CO
levels. The project walks through the full pipeline: data cleaning, exploratory
analysis, feature engineering for time series, and training/evaluating three
forecasting models.

## Dataset

- **Source:** UCI Machine Learning Repository — Air Quality dataset (9,357 hourly
  instances, 15 attributes, from a gas multisensor device deployed in a polluted area
  of an Italian city).
- **Target variable:** `CO(GT)` — true hourly averaged CO concentration (mg/m³).
- **Challenges handled:** missing values encoded as `-200`, irregular gaps in the
  hourly index, and a sensor (`NMHC(GT)`) with excessive missingness (dropped).

## Methodology

1. **Data cleaning** — parsed European date/decimal formats, replaced `-200` sentinel
   values with `NaN`, interpolated missing readings, dropped the unusable `NMHC(GT)`
   column.
2. **Exploratory analysis** — missing-value patterns, distribution checks, seasonal
   decomposition, and ACF/PACF plots to understand temporal structure and
   autocorrelation in the CO signal.
3. **Feature engineering** — lag features and rolling statistics built from the
   autocorrelation analysis, plus the other sensor readings as exogenous features.
4. **Modeling** — three models trained and evaluated on an identical train/test split:
   - **XGBoost** (baseline, tabular/lag-feature approach)
   - **LSTM** (sequence model)
   - **GRU** (sequence model)
5. **Evaluation** — RMSE, MAE, and R² on held-out test data, plus residual analysis
   and prediction-vs-actual plots for each model.

## Results

| Model | RMSE (mg/m³) | MAE (mg/m³) | R² |
|---|---|---|---|
| **XGBoost (baseline)** | **0.448** | **0.289** | **0.895** |
| LSTM | 0.572 | 0.402 | 0.829 |
| GRU | 0.588 | 0.407 | 0.820 |

The gradient-boosted **XGBoost baseline outperformed both recurrent deep learning
models** on every metric. With well-engineered lag/rolling features, a tree ensemble
captured the short-horizon CO dynamics more effectively than the LSTM/GRU sequence
models did on this dataset size — a good reminder that deep learning isn't always the
best tool for smaller, moderately-sized tabular-like time series.

![Predictions comparison](./predictions_comparison.png)
![Residuals comparison](./residuals_comparison.png)

## Repository structure

```
.
├── notebook.ipynb                 # Full pipeline: cleaning → EDA → feature engineering → modeling → evaluation
├── AirQuality.csv                 # UCI Air Quality dataset (raw)
├── missing_values_pattern.png
├── co_distribution.png
├── co_timeseries_overview.png
├── seasonal_decomposition.png
├── acf_pacf_plots.png
├── correlation_heatmap.png
├── xgboost_predictions.png
├── lstm_training_history.png
├── gru_training_history.png
├── gru_predictions.png
├── predictions_comparison.png
├── residuals_comparison.png
└── model_comparison.png
```

## Tech stack

`pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `TensorFlow / Keras` (LSTM, GRU) ·
`Matplotlib` / `Seaborn`

## How to run

1. Open `notebook.ipynb` in Jupyter (dataset is already included as `AirQuality.csv`).
2. Run all cells top to bottom — models train in a few minutes on CPU.
3. Trained models can optionally be saved locally via `joblib` (XGBoost) and Keras'
   `.save()` (LSTM/GRU) — see the last cell of each model section.
