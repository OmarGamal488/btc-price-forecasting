"""ARIMA engine — statistical baseline (§5 Phase 6 of the project doc).

ARIMA(p, d, q) on a daily closing-price series. Uses ``statsmodels`` for the
fit and forecast; ``pmdarima.auto_arima`` is the opt-in auto-order path.

Default order (1, 1, 1) is motivated by the EDA results on real BTC data:
  - ADF on price: non-stationary → d=1
  - ACF decays slowly, PACF cuts after lag 1 → p=1
  - ACF on diff(1) with one significant lag → q=1

Error model: **multiplicative** by default (``log_transform=True``). BTC
prices span two orders of magnitude over the historical window and daily
dollar volatility scales with price level — constant-percentage variance
(log-space) fits far better than constant-dollar variance (raw-space).
The back-transform applies a horizon-specific Jensen bias correction to
the point forecast; CI bounds are transformed via exp() alone (monotonic
preserves quantiles), producing intervals that are naturally asymmetric
in USD and widen more at higher price levels. Pass ``log_transform=False``
to recover classical additive-error ARIMA for comparison.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from . import diagnostics
from .base import ForecastResult

DEFAULT_ORDER: tuple[int, int, int] = (1, 1, 1)


def _future_dates(history_index: pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    """One calendar day per forecast step, starting immediately after history."""
    start = history_index[-1] + pd.Timedelta(days=1)
    return pd.date_range(start, periods=horizon, freq="D")


def _auto_order(y: pd.Series, max_p: int = 3, max_q: int = 3, d: int = 1) -> tuple[int, int, int]:
    """Stepwise auto-order search via pmdarima; falls back to (1,1,1) on error.

    We constrain the search space tightly because this is called on every
    "Generate Forecast" click — keep it fast.
    """
    try:
        import pmdarima as pm  # noqa: PLC0415  — optional, may be absent
    except Exception:
        return DEFAULT_ORDER
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = pm.auto_arima(
                y.to_numpy(),
                start_p=1, start_q=1,
                max_p=max_p, max_q=max_q,
                d=d, seasonal=False,
                stepwise=True,
                suppress_warnings=True,
                error_action="ignore",
                information_criterion="aic",
            )
            return tuple(int(x) for x in m.order)  # type: ignore[return-value]
        except Exception:
            return DEFAULT_ORDER


def fit_and_forecast(
    y_history: pd.Series,
    horizon: int,
    ci_level: float = 0.95,
    order: tuple[int, int, int] | None = None,
    auto: bool = False,
    log_transform: bool = True,
) -> ForecastResult:
    """Fit ARIMA and forecast ``horizon`` days ahead.

    Parameters
    ----------
    y_history
        Close price series with a DatetimeIndex. Missing timestamps must
        already be handled upstream (``gap_strategy="fill"`` in cleaning).
    horizon
        Number of future daily steps to forecast.
    ci_level
        Two-sided confidence level for the prediction interval (e.g. 0.95).
    order
        Explicit (p, d, q). Takes precedence over ``auto``.
    auto
        If True and ``order`` is None, use pmdarima.auto_arima.
    log_transform
        If True (default), fit on ``log(y)`` and exponentiate back — i.e.
        **multiplicative** error. BTC prices span two orders of magnitude
        and show volatility scaling with level, so constant percentage
        variance (log-space) is a much better fit than constant dollar
        variance (raw-space). Back-transform uses a horizon-specific
        Jensen bias correction: ``E[y] = exp(μ + σ_h² / 2)``. The CI
        bounds are monotonic under ``exp`` so no correction is needed on
        quantiles — the interval becomes naturally asymmetric in USD,
        wider on the upside, which matches BTC's empirical behaviour.
        Set ``False`` to recover the additive-error classical ARIMA.

    Returns
    -------
    ForecastResult
    """
    if not isinstance(y_history.index, pd.DatetimeIndex):
        raise TypeError("y_history must have a DatetimeIndex")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    y = y_history.astype(float).dropna()
    if len(y) < 30:
        raise ValueError(f"ARIMA needs at least 30 points; got {len(y)}")
    if log_transform and (y <= 0).any():
        raise ValueError(
            "log_transform=True requires strictly positive values; "
            "got non-positive entries in y_history"
        )

    # Ensure a daily frequency for proper index propagation into the forecast.
    if y.index.freq is None:
        y = y.asfreq("D").ffill()

    # Fit target — log-space if multiplicative error was requested.
    y_fit = np.log(y) if log_transform else y

    if order is None:
        order = _auto_order(y_fit) if auto else DEFAULT_ORDER

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(y_fit, order=order)
        fit = model.fit(method_kwargs={"warn_convergence": False})

    alpha = 1.0 - ci_level
    fc = fit.get_forecast(steps=horizon)
    point_vals = fc.predicted_mean
    ci = fc.conf_int(alpha=alpha)
    lower_col, upper_col = ci.columns[0], ci.columns[1]

    future_idx = _future_dates(y.index, horizon)

    if log_transform:
        # Back-transform with Jensen bias correction on the point.
        # σ_h² is the h-step forecast variance in log-space — differs
        # per step, grows with h for a unit-root model.
        var_h = fc.var_pred_mean.to_numpy()
        point_usd = np.exp(point_vals.to_numpy() + var_h / 2.0)
        lower_usd = np.exp(ci[lower_col].to_numpy())
        upper_usd = np.exp(ci[upper_col].to_numpy())

        point = pd.Series(point_usd, index=future_idx, name="point")
        lower = pd.Series(lower_usd, index=future_idx, name="lower")
        upper = pd.Series(upper_usd, index=future_idx, name="upper")
    else:
        point = pd.Series(point_vals.to_numpy(), index=future_idx, name="point")
        lower = pd.Series(ci[lower_col].to_numpy(), index=future_idx, name="lower")
        upper = pd.Series(ci[upper_col].to_numpy(), index=future_idx, name="upper")

    # Guard against nonsense (e.g. if the model diverged) — clip CI to make
    # the invariants in ForecastResult hold. statsmodels occasionally emits
    # bounds that straddle the point estimate at a float-ulp level, and the
    # Jensen bias correction on the point can in edge cases push it just
    # above the upper quantile for very high-variance steps.
    lower = np.minimum(lower, point)
    upper = np.maximum(upper, point)

    hyperparams: dict[str, Any] = {
        "order": tuple(order),
        "p": int(order[0]),
        "d": int(order[1]),
        "q": int(order[2]),
        "auto": bool(auto),
        "log_transform": bool(log_transform),
        "error_type": "multiplicative" if log_transform else "additive",
        "n_history": int(len(y)),
    }
    # Residual diagnostics. Drop the first ``p + d + q`` entries — they're
    # diffuse-initialisation artefacts that statsmodels emits before the
    # Kalman filter stabilises, and including them poisons both tests.
    trim = int(order[0] + order[1] + order[2])
    residuals = pd.Series(fit.resid).iloc[trim:] if trim > 0 else pd.Series(fit.resid)
    resid_diag = diagnostics.compute(residuals)

    artifacts: dict[str, Any] = {
        "order": tuple(order),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "llf": float(fit.llf),
        "log_transform": bool(log_transform),
        "residual_diagnostics": resid_diag.to_dict(),
        "residual_series": pd.Series(residuals).reset_index(drop=True),
    }
    return ForecastResult(
        point=point,
        lower=lower,
        upper=upper,
        ci_level=ci_level,
        model_name="ARIMA",
        hyperparams=hyperparams,
        artifacts=artifacts,
    )
