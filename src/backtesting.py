"""Backtesting — single train/test split for point-forecast evaluation.

Satisfies the assignment's section C requirement: "the system must split the
historical data to calculate performance metrics: MAE and RMSE specifically
in USD terms."

Design
------
- Holdout = the last ``test_days`` rows of the cleaned daily frame. Train on
  everything before.
- Fit the requested model on the training window with ``horizon=test_days``.
- Compare the point forecast against the actual held-out values.
- Report **MAE, RMSE, MAPE in USD** plus a **CI coverage** rate as a bonus
  metric (fraction of actuals that fell inside the forecast's own interval).

Walk-forward validation (expanding window, multiple folds) is Phase 10 in
the mentor doc — above the assignment bar but architecturally a wrap of
this function in a loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from models import arima_model, chronos_model, lstm_model, prophet_model, xgboost_model
from models.base import ForecastResult
from src.feature_engineering import FEATURE_ORDER, engineer_features


class BacktestError(ValueError):
    """Raised when backtest preconditions are violated (too short, bad model, etc.)."""


@dataclass(frozen=True)
class BacktestResult:
    """Point-forecast backtest metrics and supporting series.

    All money metrics are in **USD** (matches the assignment + CLAUDE.md rule
    that error metrics are reported in the target's native units).
    """

    model_name: str
    test_days: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    actual: pd.Series
    predicted: pd.Series
    lower: pd.Series
    upper: pd.Series
    mae: float
    rmse: float
    mape: float  # percentage, e.g. 4.2 means 4.2 %
    ci_coverage: float  # fraction [0, 1] of actuals inside [lower, upper]
    ci_level: float
    fitted_at: datetime = field(default_factory=datetime.utcnow)

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "test_days": self.test_days,
            "train": f"{self.train_start.date()} → {self.train_end.date()}",
            "test": f"{self.test_start.date()} → {self.test_end.date()}",
            "mae_usd": self.mae,
            "rmse_usd": self.rmse,
            "mape_pct": self.mape,
            "ci_coverage": self.ci_coverage,
            "ci_level": self.ci_level,
        }

    def to_frame(self) -> pd.DataFrame:
        """Wide frame for plotting or CSV export."""
        return pd.DataFrame({
            "actual": self.actual,
            "predicted": self.predicted,
            "lower": self.lower,
            "upper": self.upper,
            "error": self.actual - self.predicted,
            "abs_error": (self.actual - self.predicted).abs(),
            "pct_error": (self.actual - self.predicted) / self.actual * 100.0,
        }, index=self.actual.index)


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error, guarded against zero actuals."""
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)


def _ci_coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((actual >= lower) & (actual <= upper)))


def _fit_and_forecast(
    model_name: str,
    df_train: pd.DataFrame,
    horizon: int,
    ci_level: float,
) -> ForecastResult:
    """Dispatch to the right model module based on assignment-visible names.

    Kept in sync with ``app._run_forecast`` but without the Streamlit
    wrappers — this one is library-code, callable from tests and future
    walk-forward harnesses.
    """
    if model_name == "ARIMA":
        y = pd.Series(
            df_train["y"].to_numpy(),
            index=pd.DatetimeIndex(df_train["date"]),
            name="y",
        ).asfreq("D").ffill()
        return arima_model.fit_and_forecast(y, horizon=horizon, ci_level=ci_level)

    if model_name == "Prophet":
        y = pd.Series(
            df_train["y"].to_numpy(),
            index=pd.DatetimeIndex(df_train["date"]),
            name="y",
        )
        return prophet_model.fit_and_forecast(y, horizon=horizon, ci_level=ci_level)

    if model_name == "ElasticNet+XGBoost":
        return xgboost_model.fit_and_forecast(df_train, horizon=horizon, ci_level=ci_level)

    if model_name == "LSTM":
        return lstm_model.fit_and_forecast(df_train, horizon=horizon, ci_level=ci_level)

    if model_name == "Chronos":
        return chronos_model.fit_and_forecast(df_train, horizon=horizon, ci_level=ci_level)

    raise BacktestError(
        f"Unknown model {model_name!r}. Expected one of: "
        "'ARIMA', 'Prophet', 'ElasticNet+XGBoost', 'LSTM', 'Chronos'."
    )


def backtest(
    df_clean: pd.DataFrame,
    model_name: str,
    test_days: int = 30,
    ci_level: float = 0.95,
) -> BacktestResult:
    """Train on ``df_clean[:-test_days]``, forecast those days, score.

    Parameters
    ----------
    df_clean
        Cleaned daily OHLCV frame from ``data_cleaning.clean``; must contain
        ``date`` and ``y`` columns.
    model_name
        One of ``"ARIMA"``, ``"Prophet"``, ``"ElasticNet+XGBoost"``.
    test_days
        Holdout size (and forecast horizon for the backtest fit). Defaults
        to 30 — matches the default forecast horizon in the sidebar.
    ci_level
        Confidence level for the interval-coverage metric.

    Returns
    -------
    BacktestResult
    """
    if "date" not in df_clean.columns or "y" not in df_clean.columns:
        raise BacktestError("df_clean must have 'date' and 'y' columns")
    if test_days < 1:
        raise BacktestError(f"test_days must be >= 1, got {test_days}")
    if not (0.0 < ci_level < 1.0):
        raise BacktestError(f"ci_level must be in (0, 1), got {ci_level}")

    n_total = len(df_clean)
    # We want enough training data to beat each model's minimum history
    # requirement (ARIMA ≥ 30, Prophet ≥ 30, XGBoost ≥ 100 post-lookback).
    # 200 is a safe floor; the XGBoost module will raise its own error if it
    # doesn't get 100 training rows after feature engineering.
    if n_total - test_days < 200:
        raise BacktestError(
            f"Not enough data: need train >= 200 rows after holding out "
            f"{test_days}, got train={n_total - test_days} from total={n_total}."
        )

    df_sorted = df_clean.sort_values("date").reset_index(drop=True).copy()
    df_train = df_sorted.iloc[:-test_days].copy()
    df_test = df_sorted.iloc[-test_days:].copy()

    fc = _fit_and_forecast(model_name, df_train, horizon=test_days, ci_level=ci_level)

    # Align forecast to the test index (both are length-`test_days` daily series).
    test_index = pd.DatetimeIndex(df_test["date"])
    actual = pd.Series(df_test["y"].astype(float).to_numpy(), index=test_index, name="actual")
    predicted = pd.Series(fc.point.to_numpy(), index=test_index, name="predicted")
    lower = pd.Series(fc.lower.to_numpy(), index=test_index, name="lower")
    upper = pd.Series(fc.upper.to_numpy(), index=test_index, name="upper")

    a = actual.to_numpy()
    p = predicted.to_numpy()
    lo = lower.to_numpy()
    hi = upper.to_numpy()

    return BacktestResult(
        model_name=model_name,
        test_days=test_days,
        train_start=pd.Timestamp(df_train["date"].min()),
        train_end=pd.Timestamp(df_train["date"].max()),
        test_start=pd.Timestamp(df_test["date"].min()),
        test_end=pd.Timestamp(df_test["date"].max()),
        actual=actual,
        predicted=predicted,
        lower=lower,
        upper=upper,
        mae=_mae(a, p),
        rmse=_rmse(a, p),
        mape=_mape(a, p),
        ci_coverage=_ci_coverage(a, lo, hi),
        ci_level=ci_level,
    )


_ITERABLE_FEATURES: tuple[str, ...] = tuple(c for c in FEATURE_ORDER if c != "price_range")


@dataclass(frozen=True)
class WalkForwardResult:
    """Multi-fold expanding-window backtest across the recent history.

    Collects one :class:`BacktestResult` per fold plus summary statistics
    (mean / std of MAE, RMSE, MAPE, CI coverage) so the UI can show error
    bars rather than a single point estimate.
    """

    model_name: str
    n_folds: int
    test_days: int
    folds: list[BacktestResult] = field(default_factory=list)

    @property
    def mae_mean(self) -> float:
        return float(np.mean([f.mae for f in self.folds])) if self.folds else float("nan")

    @property
    def mae_std(self) -> float:
        return float(np.std([f.mae for f in self.folds], ddof=1)) if len(self.folds) > 1 else 0.0

    @property
    def rmse_mean(self) -> float:
        return float(np.mean([f.rmse for f in self.folds])) if self.folds else float("nan")

    @property
    def rmse_std(self) -> float:
        return float(np.std([f.rmse for f in self.folds], ddof=1)) if len(self.folds) > 1 else 0.0

    @property
    def mape_mean(self) -> float:
        return float(np.mean([f.mape for f in self.folds])) if self.folds else float("nan")

    @property
    def mape_std(self) -> float:
        return float(np.std([f.mape for f in self.folds], ddof=1)) if len(self.folds) > 1 else 0.0

    @property
    def ci_coverage_mean(self) -> float:
        return float(np.mean([f.ci_coverage for f in self.folds])) if self.folds else float("nan")

    def to_frame(self) -> pd.DataFrame:
        """One row per fold — for the UI fold-by-fold table."""
        return pd.DataFrame([
            {
                "fold": i + 1,
                "train_end": f.train_end.date(),
                "test_start": f.test_start.date(),
                "test_end": f.test_end.date(),
                "MAE (USD)": round(f.mae, 0),
                "RMSE (USD)": round(f.rmse, 0),
                "MAPE (%)": round(f.mape, 2),
                "CI coverage": f"{f.ci_coverage:.0%}",
            }
            for i, f in enumerate(self.folds)
        ])


def walk_forward_backtest(
    df_clean: pd.DataFrame,
    model_name: str,
    n_folds: int = 5,
    test_days: int = 30,
    ci_level: float = 0.95,
    one_step: bool = False,
) -> WalkForwardResult:
    """Expanding-window walk-forward backtest.

    The *last* ``n_folds * test_days`` days of history are reserved as
    contiguous, non-overlapping test windows. Fold *k* trains on all data
    up to its test window and evaluates on that window. Training window
    grows with each fold (expanding, not rolling).

    Parameters
    ----------
    df_clean
        Cleaned daily OHLCV frame.
    model_name
        One of ``"ARIMA"``, ``"Prophet"``, ``"ElasticNet+XGBoost"``.
    n_folds
        Number of non-overlapping test windows.
    test_days
        Length of each test window (also the forecast horizon per fold).
    ci_level
        Confidence level for the interval-coverage metric.
    one_step
        If True AND ``model_name == "ElasticNet+XGBoost"``, run each fold
        in the one-step-ahead mode. Ignored otherwise.
    """
    if "date" not in df_clean.columns or "y" not in df_clean.columns:
        raise BacktestError("df_clean must have 'date' and 'y' columns")
    if n_folds < 1:
        raise BacktestError(f"n_folds must be >= 1, got {n_folds}")
    if test_days < 1:
        raise BacktestError(f"test_days must be >= 1, got {test_days}")
    if not (0.0 < ci_level < 1.0):
        raise BacktestError(f"ci_level must be in (0, 1), got {ci_level}")

    n_total = len(df_clean)
    eval_budget = n_folds * test_days
    # Every fold needs at least 200 training rows (matches backtest()'s floor).
    if n_total - eval_budget < 200:
        raise BacktestError(
            f"Not enough data: need at least {eval_budget + 200} rows for "
            f"n_folds={n_folds} × test_days={test_days} + train≥200; "
            f"got {n_total}."
        )

    df_sorted = df_clean.sort_values("date").reset_index(drop=True)
    folds: list[BacktestResult] = []
    # Fold k (0-indexed): test window = rows [end - (n_folds-k)*test_days :
    # end - (n_folds-k-1)*test_days]. Earliest fold first.
    for k in range(n_folds):
        test_hi = n_total - (n_folds - k - 1) * test_days
        df_k = df_sorted.iloc[:test_hi].copy()
        if one_step and model_name == "ElasticNet+XGBoost":
            fold_result = backtest_one_step(df_k, test_days=test_days, ci_level=ci_level)
        else:
            fold_result = backtest(df_k, model_name=model_name,
                                    test_days=test_days, ci_level=ci_level)
        folds.append(fold_result)

    return WalkForwardResult(
        model_name=(folds[0].model_name if folds else model_name),
        n_folds=n_folds,
        test_days=test_days,
        folds=folds,
    )


def backtest_one_step(
    df_clean: pd.DataFrame,
    test_days: int = 30,
    ci_level: float = 0.95,
    xgb_hparams: dict[str, Any] | None = None,
) -> BacktestResult:
    """One-step-ahead ElasticNet+XGBoost backtest (Lab 4 methodology, leakage-safe).

    For each test day, predicts that day's close **using features computable
    from data before that day** (all rolling/MA features are ``.shift(1)``
    in our pipeline). No iterative feeding of predictions forward — the
    model sees real historical features for every test point.

    This is the comparable benchmark to Lab 4, with two important
    differences:

    1. **Our features are leakage-safe.** Lab 4 used un-shifted
       ``rolling(7).mean()`` which includes today's close; we shift by 1.
       Expect our RMSE to be **higher** than Lab 4's because the honest
       feature set is harder to fit.
    2. **No multi-step compounding.** Unlike the forecast tab's 30-day
       iterative roll-out, here every test prediction uses real historical
       features, not predicted ones. Expect our RMSE to be **lower** than
       the multi-step backtest RMSE.

    Parameters
    ----------
    df_clean
        Cleaned daily OHLCV frame.
    test_days
        Holdout window (last ``test_days`` rows).
    ci_level
        Confidence level for the quantile regression on residuals.
    xgb_hparams
        Overrides for the residual XGBoost models (see
        ``xgboost_model.DEFAULT_HPARAMS``).

    Returns
    -------
    BacktestResult
        Same shape as ``backtest()``; ``model_name = "ElasticNet+XGBoost (one-step)"``.
    """
    if "date" not in df_clean.columns or "y" not in df_clean.columns:
        raise BacktestError("df_clean must have 'date' and 'y' columns")
    if test_days < 1:
        raise BacktestError(f"test_days must be >= 1, got {test_days}")
    if not (0.0 < ci_level < 1.0):
        raise BacktestError(f"ci_level must be in (0, 1), got {ci_level}")

    feat, _ = engineer_features(df_clean, drop_nan=True)
    feature_cols = [c for c in _ITERABLE_FEATURES if c in feat.columns]
    n_total = len(feat)
    if n_total - test_days < 150:
        raise BacktestError(
            f"Not enough data after feature engineering: need train >= 150 rows "
            f"after holding out {test_days}, got train={n_total - test_days} "
            f"from feature-engineered total={n_total}."
        )

    feat_sorted = feat.sort_values("date").reset_index(drop=True)
    train = feat_sorted.iloc[:-test_days]
    test = feat_sorted.iloc[-test_days:]

    X_train = train[feature_cols]
    y_train = train["y"].astype(float)
    X_test = test[feature_cols]
    y_test = test["y"].astype(float)
    test_dates = pd.DatetimeIndex(test["date"])

    # Stage 1 — ElasticNet base on level prices.
    base = Pipeline([
        ("scaler", StandardScaler()),
        ("enet", ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 1.0],
            cv=5, n_alphas=20, max_iter=5000,
            random_state=42, n_jobs=1,
        )),
    ])
    base.fit(X_train, y_train)
    base_pred_train = pd.Series(base.predict(X_train), index=y_train.index)
    resid_train = y_train - base_pred_train

    # Stage 2 — XGBoost residual models (point + two quantiles).
    merged_hparams = {**xgboost_model.DEFAULT_HPARAMS, **(xgb_hparams or {})}
    alpha_lo = (1.0 - ci_level) / 2.0
    alpha_hi = 1.0 - alpha_lo

    xgb_point = XGBRegressor(objective="reg:squarederror", **merged_hparams)
    xgb_lo = XGBRegressor(objective="reg:quantileerror", quantile_alpha=alpha_lo, **merged_hparams)
    xgb_hi = XGBRegressor(objective="reg:quantileerror", quantile_alpha=alpha_hi, **merged_hparams)
    xgb_point.fit(X_train, resid_train)
    xgb_lo.fit(X_train, resid_train)
    xgb_hi.fit(X_train, resid_train)

    # Predict directly on test features — no iterative feed-forward.
    base_pred_test = base.predict(X_test)
    resid_point = xgb_point.predict(X_test)
    resid_lo_pred = xgb_lo.predict(X_test)
    resid_hi_pred = xgb_hi.predict(X_test)

    predicted = pd.Series(base_pred_test + resid_point, index=test_dates, name="predicted")
    lower = pd.Series(base_pred_test + resid_lo_pred, index=test_dates, name="lower")
    upper = pd.Series(base_pred_test + resid_hi_pred, index=test_dates, name="upper")

    # Clip invariants (in case quantiles cross the point).
    lower = pd.Series(np.minimum(lower.to_numpy(), predicted.to_numpy()), index=test_dates, name="lower")
    upper = pd.Series(np.maximum(upper.to_numpy(), predicted.to_numpy()), index=test_dates, name="upper")

    actual = pd.Series(y_test.to_numpy(), index=test_dates, name="actual")

    a = actual.to_numpy()
    p = predicted.to_numpy()
    lo = lower.to_numpy()
    hi = upper.to_numpy()

    return BacktestResult(
        model_name="ElasticNet+XGBoost (one-step)",
        test_days=test_days,
        train_start=pd.Timestamp(train["date"].min()),
        train_end=pd.Timestamp(train["date"].max()),
        test_start=pd.Timestamp(test["date"].min()),
        test_end=pd.Timestamp(test["date"].max()),
        actual=actual,
        predicted=predicted,
        lower=lower,
        upper=upper,
        mae=_mae(a, p),
        rmse=_rmse(a, p),
        mape=_mape(a, p),
        ci_coverage=_ci_coverage(a, lo, hi),
        ci_level=ci_level,
    )


__all__ = [
    "BacktestResult",
    "BacktestError",
    "WalkForwardResult",
    "backtest",
    "backtest_one_step",
    "walk_forward_backtest",
]
