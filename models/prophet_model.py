"""Prophet engine — probabilistic decomposition model (§5 Phase 6 of the doc).

Facebook Prophet fits an additive model of trend + seasonalities + extra
regressors, with piecewise-linear changepoints to absorb regime shifts
(the 2017 / 2021 / 2024 BTC bubbles, for example). Decomposition
components are saved to ``artifacts["components"]`` for the Explainability
tab (Phase 11).

BTC-specific defaults
---------------------
- **Weekly and yearly seasonality are OFF by default.** Empirical work on
  post-2015 BTC returns (Liu & Serletis, 2024; Coinbase Research, 2025)
  shows neither weekly nor monthly calendar effects are statistically
  reliable predictors of the *mean* return. Leaving them on fits Fourier
  coefficients to noise. Both can be toggled on for diagnostics.
- **`days_since_halving` is added as an external regressor by default.**
  The 4-year halving cycle is BTC's most durable macro driver; halving
  dates are deterministic (every 210,000 blocks) so the regressor's
  future values are computable from calendar arithmetic alone — no
  secondary forecasting stage required.
- **No country holidays.** BTC is a 24/7 market; US/EU holidays affect
  volume (and higher moments) but not mean returns.

Uncertainty: Prophet draws samples from the posterior; the ``interval_width``
parameter sets the CI level directly — we pass it through from the sidebar.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

# Silence cmdstanpy's chatty INFO logs BEFORE importing Prophet — prophet's
# fit() emits "Chain [1] start/done processing" per run otherwise.
for _name in ("cmdstanpy", "prophet"):
    logging.getLogger(_name).setLevel(logging.WARNING)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from prophet import Prophet  # noqa: E402

from . import diagnostics  # noqa: E402
from .base import ForecastResult  # noqa: E402

# Bitcoin halving schedule — past events plus the next projected one.
# Halvings occur every 210,000 blocks (~4 years). Projected dates are block-
# rate estimates and may drift by a few weeks; we accept that imprecision
# because the regressor is a slowly-varying day counter.
_HALVINGS: pd.DatetimeIndex = pd.to_datetime([
    "2012-11-28",
    "2016-07-09",
    "2020-05-11",
    "2024-04-19",
    "2028-04-20",  # projected
    "2032-04-01",  # projected — covers any deep future horizon
])

_REGRESSOR_NAME = "days_since_halving"


def _days_since_halving(ds: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Days elapsed since the most recent halving on or before each date.

    Deterministic and computable for any future date — which is what makes
    this regressor safe to use at forecast / test time. See the Phase 6
    docs for the "deterministic vs stochastic regressors" rule.
    """
    ds_arr = pd.to_datetime(ds)
    halvings_ns = _HALVINGS.view("int64")
    ds_ns = pd.DatetimeIndex(ds_arr).view("int64")
    # Index of the most recent halving ≤ each date.
    idx = np.searchsorted(halvings_ns, ds_ns, side="right") - 1
    # Dates earlier than the first recorded halving get clamped to index 0,
    # which gives a negative offset — turn that into 0 so the regressor
    # is well-defined across the whole historical window.
    idx_clipped = np.clip(idx, 0, len(_HALVINGS) - 1)
    deltas = (pd.DatetimeIndex(ds_arr) - _HALVINGS[idx_clipped]).days.to_numpy()
    return np.maximum(deltas, 0).astype(float)


def _to_prophet_frame(y_history: pd.Series) -> pd.DataFrame:
    """Prophet requires 'ds' (datetime) and 'y' (float); extra columns pass through as regressors."""
    if not isinstance(y_history.index, pd.DatetimeIndex):
        raise TypeError("y_history must have a DatetimeIndex")
    return pd.DataFrame({
        "ds": y_history.index,
        "y": y_history.astype(float).to_numpy(),
    })


def fit_and_forecast(
    y_history: pd.Series,
    horizon: int,
    ci_level: float = 0.95,
    changepoint_prior_scale: float = 0.05,
    seasonality_mode: str = "additive",
    weekly_seasonality: bool = False,
    yearly_seasonality: bool = False,
    daily_seasonality: bool = False,
    use_halving_regressor: bool = True,
) -> ForecastResult:
    """Fit Prophet and forecast ``horizon`` days ahead.

    Parameters
    ----------
    y_history
        Close price series with a DatetimeIndex.
    horizon
        Number of future daily steps to forecast.
    ci_level
        Two-sided confidence level; passed to Prophet as ``interval_width``.
    changepoint_prior_scale
        Flexibility of the trend's piecewise linear changepoints. Higher =
        the trend bends more readily (at the cost of overfitting).
    seasonality_mode
        ``"additive"`` (default) or ``"multiplicative"`` if the amplitude of
        the seasonal swings grows with the level.
    weekly_seasonality
        Default **False** for BTC. Revisiting Seasonality (Liu & Serletis,
        2024) shows the Monday effect does not persist post-2015; leaving
        this on fits Fourier coefficients to noise. Toggle ``True`` for
        diagnostics or if the users insist on the component plot.
    yearly_seasonality
        Default **False**. Coinbase Research (Sep 2025) finds month-of-year
        is not a statistically dependable predictor of BTC returns — the
        September-decline folklore broke in 2023/2024. Kept as a toggle.
    daily_seasonality
        Default False — the data is daily bars, no intra-day cycle to fit.
    use_halving_regressor
        Default **True**. Add ``days_since_halving`` as an external regressor.
        Halving dates are deterministic (every 210,000 blocks ≈ 4 years) so
        the regressor is computable for any future date without a secondary
        forecast — this is what makes it leakage-safe. Disable for ablation
        studies.

    Returns
    -------
    ForecastResult
        ``artifacts["components"]`` holds the Prophet decomposition frame
        (trend / weekly / yearly / extra_regressors columns, both in-sample
        and future).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    df = _to_prophet_frame(y_history)
    if len(df) < 30:
        raise ValueError(f"Prophet needs at least 30 points; got {len(df)}")

    if use_halving_regressor:
        df[_REGRESSOR_NAME] = _days_since_halving(df["ds"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(
            interval_width=ci_level,
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_mode=seasonality_mode,
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
            daily_seasonality=daily_seasonality,
        )
        if use_halving_regressor:
            model.add_regressor(_REGRESSOR_NAME)
        model.fit(df)

    future = model.make_future_dataframe(periods=horizon, freq="D", include_history=False)
    if use_halving_regressor:
        future[_REGRESSOR_NAME] = _days_since_halving(future["ds"])
    forecast = model.predict(future)

    idx = pd.DatetimeIndex(forecast["ds"].to_numpy())
    point = pd.Series(forecast["yhat"].to_numpy(), index=idx, name="point")
    lower = pd.Series(forecast["yhat_lower"].to_numpy(), index=idx, name="lower")
    upper = pd.Series(forecast["yhat_upper"].to_numpy(), index=idx, name="upper")

    # Component decomposition across full history + future — useful for the
    # Explainability tab (§11). Store as a narrow DataFrame.
    in_and_out = pd.concat(
        [model.history[["ds"]].assign(_role="history"),
         future[["ds"]].assign(_role="future")],
        ignore_index=True,
    )
    if use_halving_regressor:
        in_and_out[_REGRESSOR_NAME] = _days_since_halving(in_and_out["ds"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comp = model.predict(in_and_out.drop(columns="_role"))
    possible_cols = ("trend", "weekly", "yearly", "holidays", "extra_regressors_additive",
                     "extra_regressors_multiplicative", _REGRESSOR_NAME)
    component_cols = [c for c in possible_cols if c in comp.columns]
    components = comp[["ds", *component_cols]].rename(columns={"ds": "date"}).set_index("date")

    hyperparams: dict[str, Any] = {
        "changepoint_prior_scale": changepoint_prior_scale,
        "seasonality_mode": seasonality_mode,
        "weekly_seasonality": weekly_seasonality,
        "yearly_seasonality": yearly_seasonality,
        "daily_seasonality": daily_seasonality,
        "use_halving_regressor": use_halving_regressor,
        "n_history": int(len(df)),
    }
    # Residual diagnostics — Prophet's in-sample fit vs. actual targets.
    # ``comp`` already holds yhat for history + future; take the history
    # slice and subtract from y to get residuals (all in price space).
    history_mask = in_and_out["_role"].to_numpy() == "history"
    yhat_history = comp.loc[history_mask, "yhat"].to_numpy()
    y_actual = df["y"].to_numpy()
    residuals = pd.Series(y_actual - yhat_history)
    resid_diag = diagnostics.compute(residuals)

    artifacts: dict[str, Any] = {
        "components": components,
        "changepoints": list(model.changepoints),
        "n_changepoints": int(len(model.changepoints)),
        "regressors": list(model.extra_regressors.keys()) if hasattr(model, "extra_regressors") else [],
        "residual_diagnostics": resid_diag.to_dict(),
        "residual_series": residuals.reset_index(drop=True),
    }
    return ForecastResult(
        point=point,
        lower=lower,
        upper=upper,
        ci_level=ci_level,
        model_name="Prophet",
        hyperparams=hyperparams,
        artifacts=artifacts,
    )
