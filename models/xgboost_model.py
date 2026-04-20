"""Hybrid ElasticNet + XGBoost engine — ML paradigm (§5 Phase 7 of the project doc).

Two-stage stacked learner:

1. **ElasticNet base learner** (with StandardScaler) fits a *linear* map from
   the engineered feature matrix to the next-day close. ElasticNetCV selects
   ``alpha`` and ``l1_ratio`` by 5-fold CV on the training window.
2. **XGBoost residual learner** fits the residuals ``y - ŷ_base`` with three
   regressors:
     - a **point** model with squared-error objective
     - a **lower-quantile** model at ``α = (1 - ci_level) / 2``
     - an **upper-quantile** model at ``1 - α``

At prediction time the point forecast is ``ŷ = ŷ_base + ŷ_residual``; the CI
bounds are ``ŷ_base + residual_quantile_lo/hi`` (so the interval is
asymmetric around the point, which correctly reflects a heavy-tailed residual
distribution — BTC daily returns show excess kurtosis ≈ 19).

Why hybrid?
-----------
Plain XGBoost on price cannot extrapolate — a tree's leaf prediction is the
average of training targets in that leaf, so forecasts are capped at
``max(y_train)``. On BTC this is catastrophic whenever the forecast window
enters a new all-time-high regime. The linear base learner handles
extrapolation via its coefficient on lag features; the residual model
captures the nonlinear/seasonal structure a linear model can't.

Multi-step prediction is iterative: predict day t+1, append it as a
synthetic close, recompute features off the extended series, predict t+2,
repeat. ``price_range`` is excluded from the feature set because future
High/Low are unknown; the remaining 15 features are derivable from price +
calendar.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.feature_engineering import FEATURE_ORDER, engineer_features

from . import diagnostics
from .base import ForecastResult

# Features safe for iterative prediction (excludes price_range — see module docstring).
_ITERABLE_FEATURES: tuple[str, ...] = tuple(c for c in FEATURE_ORDER if c != "price_range")

DEFAULT_HPARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "tree_method": "hist",
    "random_state": 42,
    "verbosity": 0,
}

# ElasticNetCV search grid — small enough to stay fast in an interactive UI.
_ENET_L1_RATIOS: tuple[float, ...] = (0.1, 0.5, 0.7, 0.9, 1.0)
_ENET_CV_FOLDS = 5
_ENET_N_ALPHAS = 20
_ENET_MAX_ITER = 5000


def _fit_base_learner(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Fit a scaled ElasticNetCV pipeline on the full training window.

    StandardScaler is required: ElasticNet's L1/L2 penalties are scale-
    sensitive, and our feature matrix mixes dollar-scale lags with unit-
    scale returns and 0..6 day-of-week ordinals. CV picks ``alpha`` and
    ``l1_ratio`` from a constrained grid to keep fit time bounded.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("enet", ElasticNetCV(
            l1_ratio=list(_ENET_L1_RATIOS),
            cv=_ENET_CV_FOLDS,
            n_alphas=_ENET_N_ALPHAS,
            max_iter=_ENET_MAX_ITER,
            random_state=42,
            n_jobs=1,  # the outer app thread is already interactive
        )),
    ])
    with warnings.catch_warnings():
        # Silence ConvergenceWarning for paths at the tight end of the alpha grid.
        warnings.simplefilter("ignore")
        pipe.fit(X, y)
    return pipe


def _train_residual_models(
    X: pd.DataFrame,
    resid: pd.Series,
    alpha_lo: float,
    alpha_hi: float,
    hparams: dict[str, Any],
) -> tuple[XGBRegressor, XGBRegressor, XGBRegressor]:
    """Fit the three residual models (point + two quantile) on ``resid``."""
    point = XGBRegressor(objective="reg:squarederror", **hparams)
    lo = XGBRegressor(objective="reg:quantileerror", quantile_alpha=alpha_lo, **hparams)
    hi = XGBRegressor(objective="reg:quantileerror", quantile_alpha=alpha_hi, **hparams)
    point.fit(X, resid)
    lo.fit(X, resid)
    hi.fit(X, resid)
    return point, lo, hi


def _predict_iteratively(
    df_clean: pd.DataFrame,
    horizon: int,
    feature_cols: list[str],
    base_learner: Pipeline,
    model_point: XGBRegressor,
    model_lo: XGBRegressor,
    model_hi: XGBRegressor,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Run an H-step iterative forecast with base + residual models.

    At each step:
      - append a placeholder row with last-known close,
      - recompute features off the extended series,
      - predict trend via the ElasticNet pipeline,
      - predict residual (point + two quantiles) via XGBoost,
      - final point = trend + residual_point, CI = trend + residual_quantile,
      - feed the final point back as the next-step close.
    """
    work = df_clean.copy()
    last_date = work["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    points: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []

    for target_date in future_dates:
        last_close = float(work["close"].iloc[-1])
        placeholder: dict[str, Any] = {
            "date": target_date,
            "close": last_close,
            "y": last_close,
        }
        for opt in ("open", "high", "low", "volume"):
            if opt in work.columns:
                placeholder[opt] = float(work[opt].iloc[-1])
        work = pd.concat([work, pd.DataFrame([placeholder])], ignore_index=True)

        feat, _ = engineer_features(work, drop_nan=False)
        x_row = feat.iloc[[-1]][feature_cols]

        trend = float(base_learner.predict(x_row)[0])
        resid_point = float(model_point.predict(x_row)[0])
        resid_lo = float(model_lo.predict(x_row)[0])
        resid_hi = float(model_hi.predict(x_row)[0])

        yhat = trend + resid_point
        y_lo = trend + resid_lo
        y_hi = trend + resid_hi

        points.append(yhat)
        lowers.append(min(y_lo, yhat))
        uppers.append(max(y_hi, yhat))

        work.at[work.index[-1], "close"] = yhat
        work.at[work.index[-1], "y"] = yhat

    return (
        pd.Series(points, index=future_dates, name="point"),
        pd.Series(lowers, index=future_dates, name="lower"),
        pd.Series(uppers, index=future_dates, name="upper"),
    )


def fit_and_forecast(
    df_clean: pd.DataFrame,
    horizon: int,
    ci_level: float = 0.95,
    hparams: dict[str, Any] | None = None,
) -> ForecastResult:
    """Fit ElasticNet base + XGBoost residual models and produce an H-step forecast.

    Parameters
    ----------
    df_clean
        The cleaned daily OHLCV frame from ``data_cleaning.clean``. Must
        contain ``date``, ``close``, and ``y`` columns.
    horizon
        Number of future days to predict.
    ci_level
        Two-sided confidence level (e.g. 0.95 → α=0.025 / α=0.975).
    hparams
        Optional overrides merged over :data:`DEFAULT_HPARAMS` for the
        XGBoost residual models. The ElasticNetCV grid is fixed (module-level).

    Returns
    -------
    ForecastResult
        ``artifacts`` contains:
          - ``base_learner`` — fitted sklearn Pipeline (scaler + ElasticNetCV)
          - ``base_coefficients`` — dict of {feature: scaled-space coefficient}
          - ``base_intercept`` — float
          - ``base_l1_ratio`` / ``base_alpha`` — CV-selected hyperparams
          - ``residual_booster`` — fitted point XGBoost on residuals (Phase 11 SHAP)
          - ``booster`` — alias of ``residual_booster`` (backward compat)
          - ``quantile_lo`` / ``quantile_hi`` — fitted residual quantile models
          - ``feature_importances`` — XGBoost residual model importances
          - ``top_5_features`` / ``top_5_base_features`` — top drivers for each stage
          - ``feature_cols`` / ``n_train`` / ``residual_std``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if "date" not in df_clean.columns or "close" not in df_clean.columns:
        raise ValueError("df_clean must have 'date' and 'close' columns")

    feat, meta = engineer_features(df_clean, drop_nan=True)
    feature_cols = [c for c in _ITERABLE_FEATURES if c in feat.columns]
    if len(feat) < 100:
        raise ValueError(
            f"XGBoost needs at least 100 training rows (post-lookback); got {len(feat)}"
        )

    X_train = feat[feature_cols]
    y_train = feat["y"].astype(float)

    # Stage 1 — ElasticNet base learner on the level series.
    base_learner = _fit_base_learner(X_train, y_train)
    y_base_train = pd.Series(base_learner.predict(X_train), index=y_train.index, name="y_base")
    resid_train = (y_train - y_base_train).rename("resid")

    # Stage 2 — three XGBoost regressors on the residuals.
    merged_hparams = {**DEFAULT_HPARAMS, **(hparams or {})}
    alpha_lo = (1.0 - ci_level) / 2.0
    alpha_hi = 1.0 - alpha_lo

    model_point, model_lo, model_hi = _train_residual_models(
        X_train, resid_train, alpha_lo, alpha_hi, merged_hparams
    )

    point, lower, upper = _predict_iteratively(
        df_clean, horizon, feature_cols,
        base_learner, model_point, model_lo, model_hi,
    )

    # Base-learner diagnostics (on scaled features — comparable across columns).
    enet: ElasticNetCV = base_learner.named_steps["enet"]  # type: ignore[assignment]
    base_coeffs = dict(zip(feature_cols, enet.coef_.tolist(), strict=True))
    top_5_base = sorted(
        base_coeffs.items(), key=lambda kv: abs(kv[1]), reverse=True
    )[:5]

    # Residual-model diagnostics.
    importances = dict(
        zip(feature_cols, model_point.feature_importances_.tolist(), strict=True)
    )
    top_5 = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:5]

    residual_std = float(np.std(resid_train.to_numpy(), ddof=1))

    # In-sample residual diagnostics for the full two-stage hybrid:
    #   final_residual = y - (base_pred + xgb_residual_pred)
    # Caveat: XGBoost heavily overfits training data, so LB/JB on these will
    # look cleaner than on held-out data. Walk-forward residuals (Phase 10)
    # are the honest version. We compute in-sample for consistency with
    # ARIMA / Prophet's fit.resid-based diagnostics, and note the caveat
    # in the UI via the model_name.
    resid_point_train = pd.Series(model_point.predict(X_train), index=y_train.index)
    final_residuals_train = resid_train - resid_point_train
    resid_diag = diagnostics.compute(final_residuals_train)

    result_hparams: dict[str, Any] = {
        "alpha_lo": alpha_lo,
        "alpha_hi": alpha_hi,
        "n_train": int(len(X_train)),
        "n_features": len(feature_cols),
        "base_l1_ratio": float(enet.l1_ratio_),
        "base_alpha": float(enet.alpha_),
        **{k: v for k, v in merged_hparams.items() if k != "verbosity"},
    }
    artifacts: dict[str, Any] = {
        "base_learner": base_learner,
        "base_coefficients": base_coeffs,
        "base_intercept": float(enet.intercept_),
        "top_5_base_features": top_5_base,
        "residual_booster": model_point,
        "booster": model_point,  # backward-compat alias for Phase 11 SHAP
        "quantile_lo": model_lo,
        "quantile_hi": model_hi,
        "feature_cols": list(feature_cols),
        "feature_importances": importances,
        "top_5_features": top_5,
        "residual_std": residual_std,
        "residual_diagnostics": resid_diag.to_dict(),
        "residual_series": final_residuals_train.reset_index(drop=True),
        "training_rows_dropped_nan": int(meta.rows_dropped_nan),
    }
    return ForecastResult(
        point=point,
        lower=lower,
        upper=upper,
        ci_level=ci_level,
        model_name="ElasticNet+XGBoost",
        hyperparams=result_hparams,
        artifacts=artifacts,
    )


__all__ = ["fit_and_forecast", "DEFAULT_HPARAMS"]
