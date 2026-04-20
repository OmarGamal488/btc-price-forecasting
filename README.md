---
title: Bitcoin Price Forecasting Portal
emoji: 📈
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Bitcoin Price Forecasting Portal

An interactive Streamlit + Plotly web app for Bitcoin price forecasting.
Upload a Kaggle BTC CSV, explore it, and run **five forecasting engines**
side-by-side with backtesting in USD.

🚀 **Live demo:** [huggingface.co/spaces/OmarGamal48812/btc-price-forecasting](https://huggingface.co/spaces/OmarGamal48812/btc-price-forecasting)

**Author:** Omar Gamal ElKady — ITI Advanced AI Program, Track AI, Intake 46.

---

## What it does

- **5 models:** ARIMA (multiplicative), Prophet (with halving regressor), ElasticNet + XGBoost (hybrid), LSTM (MC-dropout), Chronos (zero-shot foundation model).
- **5 tabs:** EDA & Stats, Feature Engineering, Forecast, Backtesting, Explainability.
- **Backtesting:** single-split and walk-forward, with **MAE / RMSE / MAPE in USD** plus CI coverage.

## Dataset

[Kaggle — Comprehensive BTCUSD 1m Data](https://www.kaggle.com/datasets/imranbukhari/comprehensive-btcusd-1m-data).
The app auto-resamples 1-minute data to daily on upload, so any file from
this dataset works directly. A pre-resampled daily file is provided at
`data/processed/BTCUSD_1m_Combined_Index_daily.csv` for quick testing.

---

## Run it

### With Docker (recommended)

```bash
mkdir -p data/raw data/processed mlruns 
docker compose up --build                 
```

Open <http://localhost:8501>.

### With `uv` (local)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run app.py --server.port 8501
```

---

## How the models handle crypto-market volatility

Bitcoin is **heteroscedastic** (volatility grows with price level) and has
**fat-tailed returns** (kurtosis ~6–10 vs Gaussian 3). Each engine handles
this differently:

| Engine | Volatility handling |
|---|---|
| **ARIMA** | Fits on `log(close)` for constant-percentage variance; back-transform uses a Jensen bias correction, producing intervals that are asymmetric in USD and widen at higher price levels. |
| **Prophet** | Piecewise-linear trend with changepoints absorbs regime shifts (2017, 2021, 2022). Intervals come from posterior sampling including future changepoint simulation. |
| **ElasticNet + XGBoost** | ElasticNet extracts linear trend; XGBoost learns residuals. Uncertainty via quantile regression — directly fits α / 1−α quantiles, capturing fat tails without a Gaussian assumption. |
| **LSTM** | Trained on `log(close)` with dropout=0.2. **Monte Carlo dropout** at inference: 50 forward passes per step → empirical percentiles form the CI. No distributional assumption. |
| **Chronos** | Zero-shot pretrained transformer — returns native quantile forecasts. Volatility handling is whatever the model learned from its ~1-trillion-token pretraining corpus. |

---

## Tech stack

Python 3.11 • Streamlit • Plotly • statsmodels + pmdarima • Prophet •
scikit-learn + XGBoost • PyTorch (CPU) • chronos-forecasting • uv •
Docker.

---

## License

For educational use (ITI Advanced AI Program course assignment).
