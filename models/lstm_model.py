"""LSTM engine — deep-learning paradigm (§5 Phase 8 of the project doc).

A two-layer LSTM over the engineered feature matrix, with **Monte Carlo
dropout** at inference for uncertainty quantification.

Architecture
------------
Input   :  [batch, seq_len=30, n_features=15]
LSTM    :  hidden_size=64, num_layers=2, dropout=0.2
Head    :  Linear(64 → 1) — predicts next-day close (in log-space)
Output  :  scalar per sequence

Training
--------
- MSE loss on scaled log(close) targets
- Adam @ lr=1e-3
- 50 epochs, batch_size=32
- Early stop if train loss doesn't improve for 10 epochs

Uncertainty: Monte Carlo dropout
--------------------------------
At inference, dropout stays *on* (``model.train()`` mode selectively for
dropout layers). We run ``N_MC_SAMPLES`` forward passes per forecast
step and take the empirical 2.5% / 97.5% percentiles as the CI.

Multi-step prediction: iterative — predict day t+1, append the prediction
to the feature frame, recompute the next day's features from it, slide
the window forward, repeat. Same semantics as the XGBoost iterative path.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import FEATURE_ORDER, engineer_features

from . import diagnostics
from .base import ForecastResult

# Features safe for iterative prediction.
_ITERABLE_FEATURES: tuple[str, ...] = tuple(c for c in FEATURE_ORDER if c != "price_range")

DEFAULT_HPARAMS: dict[str, Any] = {
    "seq_len": 30,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "lr": 1e-3,
    "epochs": 50,
    "batch_size": 32,
    "early_stop_patience": 10,
    "seed": 42,
}
N_MC_SAMPLES = 50  # MC-dropout samples per forecast step


class _LSTMRegressor(nn.Module):
    """Two-layer LSTM → linear head. Dropout on the LSTM stack."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, n_features]
        out, _ = self.lstm(x)
        last = out[:, -1, :]  # [batch, hidden_size]
        last = self.dropout(last)
        return self.head(last).squeeze(-1)  # [batch]


def _make_sequences(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X_seq, y_next) supervised pairs.

    For each t in [seq_len, N), X_seq[t] = features[t-seq_len : t] and
    y_next[t] = target[t]. The feature matrix is already shifted by 1 in
    our engineered pipeline, so this is leakage-safe.
    """
    X = feat_df[feature_cols].to_numpy(dtype=np.float32)
    y = feat_df[target_col].to_numpy(dtype=np.float32)
    n = len(X)
    if n <= seq_len:
        return np.empty((0, seq_len, X.shape[1])), np.empty((0,))
    xs = np.stack([X[i - seq_len:i] for i in range(seq_len, n)])
    ys = y[seq_len:]
    return xs, ys


def _train(
    model: _LSTMRegressor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    hparams: dict[str, Any],
    device: torch.device,
) -> list[float]:
    """Minibatch train with early stopping on training loss."""
    X_t = torch.from_numpy(X_train).to(device)
    y_t = torch.from_numpy(y_train).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hparams["lr"])
    loss_fn = nn.MSELoss()
    batch_size = int(hparams["batch_size"])
    epochs = int(hparams["epochs"])
    patience = int(hparams["early_stop_patience"])
    n = len(X_t)

    losses: list[float] = []
    best_loss = float("inf")
    stale = 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = X_t[idx]
            yb = y_t[idx]
            opt.zero_grad()
            yhat = model(xb)
            loss = loss_fn(yhat, yb)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(idx)
        epoch_loss /= n
        losses.append(epoch_loss)
        if epoch_loss < best_loss - 1e-6:
            best_loss = epoch_loss
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return losses


@torch.no_grad()
def _mc_forward(model: _LSTMRegressor, x: torch.Tensor, n_samples: int) -> np.ndarray:
    """Run ``n_samples`` forward passes with dropout ENABLED. Returns [n_samples]."""
    model.train()  # keep dropout on
    samples = np.empty(n_samples, dtype=np.float32)
    for i in range(n_samples):
        y = model(x)
        samples[i] = float(y.squeeze().detach().cpu().numpy())
    return samples


def fit_and_forecast(
    df_clean: pd.DataFrame,
    horizon: int,
    ci_level: float = 0.95,
    hparams: dict[str, Any] | None = None,
) -> ForecastResult:
    """Fit an LSTM on the engineered feature window and forecast iteratively.

    Target is ``log(close)`` so the network learns on a scale-invariant
    signal (BTC close spans 2 orders of magnitude over the historical
    window — training on raw prices is numerically unstable).

    Parameters
    ----------
    df_clean
        Cleaned daily OHLCV frame (``date``, ``close``, ``y`` columns).
    horizon
        Number of future days to forecast.
    ci_level
        Two-sided CI level. MC dropout percentiles at ``(1-ci_level)/2`` and
        ``1-(1-ci_level)/2``.
    hparams
        Optional overrides for ``DEFAULT_HPARAMS``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if "date" not in df_clean.columns or "close" not in df_clean.columns:
        raise ValueError("df_clean must have 'date' and 'close' columns")

    merged = {**DEFAULT_HPARAMS, **(hparams or {})}
    seed = int(merged["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")  # daily data is tiny; avoid CUDA entanglement

    feat, meta = engineer_features(df_clean, drop_nan=True)
    feature_cols = [c for c in _ITERABLE_FEATURES if c in feat.columns]
    seq_len = int(merged["seq_len"])
    if len(feat) < seq_len + 50:
        raise ValueError(
            f"LSTM needs at least {seq_len + 50} training rows (post-lookback); "
            f"got {len(feat)}."
        )

    # Target: log(close). Input features: standardized. Target: standardized.
    target_raw = np.log(feat["y"].astype(float).to_numpy())
    feat_work = feat.copy()
    feat_work["_log_y"] = target_raw

    feat_scaler = StandardScaler()
    feat_work[feature_cols] = feat_scaler.fit_transform(feat_work[feature_cols])

    tgt_scaler = StandardScaler()
    target_scaled = tgt_scaler.fit_transform(target_raw.reshape(-1, 1)).ravel()
    feat_work["_tgt"] = target_scaled

    X_seq, y_seq = _make_sequences(feat_work, feature_cols, "_tgt", seq_len)
    if len(X_seq) < 50:
        raise ValueError(
            f"Not enough supervised sequences after windowing: got {len(X_seq)}."
        )

    model = _LSTMRegressor(
        n_features=len(feature_cols),
        hidden_size=int(merged["hidden_size"]),
        num_layers=int(merged["num_layers"]),
        dropout=float(merged["dropout"]),
    ).to(device)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        losses = _train(model, X_seq, y_seq, merged, device)

    # ----- Iterative multi-step forecast with MC dropout CI ---------------
    alpha = (1.0 - ci_level) / 2.0
    lo_pct = 100.0 * alpha
    hi_pct = 100.0 * (1.0 - alpha)

    work = df_clean.copy()
    last_date = work["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    point_vals: list[float] = []
    lower_vals: list[float] = []
    upper_vals: list[float] = []

    for target_date in future_dates:
        last_close = float(work["close"].iloc[-1])
        placeholder: dict[str, Any] = {
            "date": target_date,
            "close": last_close,
            "y": last_close,
        }
        for opt_col in ("open", "high", "low", "volume"):
            if opt_col in work.columns:
                placeholder[opt_col] = float(work[opt_col].iloc[-1])
        work = pd.concat([work, pd.DataFrame([placeholder])], ignore_index=True)

        # Recompute features over the extended series.
        ext_feat, _ = engineer_features(work, drop_nan=False)
        # Drop leading NaN rows so the window lookback works.
        ext_feat = ext_feat.dropna(subset=feature_cols).reset_index(drop=True)
        if len(ext_feat) < seq_len:
            # Not enough history yet — fall back to the last known close.
            yhat = last_close
            y_lo = last_close
            y_hi = last_close
        else:
            tail = ext_feat.iloc[-seq_len:][feature_cols].to_numpy(dtype=np.float32)
            tail_scaled = feat_scaler.transform(tail).astype(np.float32)
            x_in = torch.from_numpy(tail_scaled).unsqueeze(0).to(device)  # [1, seq_len, F]

            samples_scaled = _mc_forward(model, x_in, N_MC_SAMPLES)
            # Inverse-scale log-target → exp back to price.
            samples_log = tgt_scaler.inverse_transform(
                samples_scaled.reshape(-1, 1)
            ).ravel()
            samples_price = np.exp(samples_log)
            yhat = float(np.mean(samples_price))
            y_lo = float(np.percentile(samples_price, lo_pct))
            y_hi = float(np.percentile(samples_price, hi_pct))

        point_vals.append(yhat)
        lower_vals.append(min(y_lo, yhat))
        upper_vals.append(max(y_hi, yhat))

        # Feed the point forecast back as the next step's close.
        work.at[work.index[-1], "close"] = yhat
        work.at[work.index[-1], "y"] = yhat

    point = pd.Series(point_vals, index=future_dates, name="point")
    lower = pd.Series(lower_vals, index=future_dates, name="lower")
    upper = pd.Series(upper_vals, index=future_dates, name="upper")

    # Training residuals for the diagnostics expander.
    model.eval()
    with torch.no_grad():
        X_full = torch.from_numpy(X_seq).to(device)
        yhat_train_scaled = model(X_full).detach().cpu().numpy()
    yhat_train_log = tgt_scaler.inverse_transform(yhat_train_scaled.reshape(-1, 1)).ravel()
    y_train_log = tgt_scaler.inverse_transform(y_seq.reshape(-1, 1)).ravel()
    resid_train = pd.Series(np.exp(y_train_log) - np.exp(yhat_train_log))
    resid_diag = diagnostics.compute(resid_train)

    hyperparams: dict[str, Any] = {
        "seq_len": seq_len,
        "hidden_size": int(merged["hidden_size"]),
        "num_layers": int(merged["num_layers"]),
        "dropout": float(merged["dropout"]),
        "lr": float(merged["lr"]),
        "epochs_run": len(losses),
        "epochs_max": int(merged["epochs"]),
        "batch_size": int(merged["batch_size"]),
        "n_features": len(feature_cols),
        "n_train_sequences": int(len(X_seq)),
        "n_mc_samples": N_MC_SAMPLES,
        "ci_level": ci_level,
        "seed": seed,
    }
    artifacts: dict[str, Any] = {
        "feature_cols": list(feature_cols),
        "loss_curve": losses,
        "final_train_loss": float(losses[-1]) if losses else float("nan"),
        "residual_diagnostics": resid_diag.to_dict(),
        "residual_series": resid_train.reset_index(drop=True),
        "training_rows_dropped_nan": int(meta.rows_dropped_nan),
    }
    return ForecastResult(
        point=point,
        lower=lower,
        upper=upper,
        ci_level=ci_level,
        model_name="LSTM",
        hyperparams=hyperparams,
        artifacts=artifacts,
    )


__all__ = ["fit_and_forecast", "DEFAULT_HPARAMS"]
