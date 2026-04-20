"""EDA + statistical analysis primitives — pure functions, no Streamlit.

Covers §7 Phase 3 / §8 Tab 1 of the project documentation:
- seasonal decomposition (additive / multiplicative)
- daily returns + Value-at-Risk (VaR)
- ADF stationarity test
- ACF / PACF
- rolling volatility

All functions accept a ``pandas.Series`` indexed by ``DatetimeIndex`` (daily
frequency assumed — caller is responsible for passing a daily-resampled
series).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import DecomposeResult, seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf

DecompMode = Literal["additive", "multiplicative"]


@dataclass
class ADFResult:
    statistic: float
    pvalue: float
    lags_used: int
    nobs: int
    critical_values: dict[str, float]
    is_stationary_5pct: bool

    @property
    def verdict(self) -> str:
        return "Stationary (reject H0)" if self.is_stationary_5pct else "Non-stationary (fail to reject H0)"


@dataclass
class ReturnsSummary:
    returns: pd.Series          # simple daily returns (pct change)
    log_returns: pd.Series      # log returns
    mean: float
    std: float
    skew: float
    kurtosis: float             # excess kurtosis (Fisher)
    var_95: float               # 5th percentile of returns (loss tail)
    var_99: float               # 1st percentile
    worst_day: tuple[pd.Timestamp, float]
    best_day: tuple[pd.Timestamp, float]


def _as_datetime_indexed(series: pd.Series) -> pd.Series:
    """Coerce to float and require a DatetimeIndex (for plotting / resampling)."""
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex")
    return series.astype(float).dropna()


def _as_floats(series: pd.Series) -> pd.Series:
    """Coerce to float; index type is irrelevant for pure-value statistics."""
    return series.astype(float).dropna()


def decompose(
    series: pd.Series,
    period: int = 365,
    mode: DecompMode = "additive",
) -> DecomposeResult:
    """Wrap ``seasonal_decompose`` with a few hard-earned guards.

    Multiplicative decomposition requires strictly positive values; we raise a
    clear error rather than let statsmodels produce silent NaNs. The caller
    chooses ``period`` — typical BTC choices are 7 (weekly), 30 (monthly),
    365 (yearly).
    """
    s = _as_datetime_indexed(series)
    if len(s) < 2 * period:
        raise ValueError(
            f"Need at least {2 * period} observations for period={period}; "
            f"got {len(s)}."
        )
    if mode == "multiplicative" and (s <= 0).any():
        raise ValueError("multiplicative decomposition requires strictly positive values")
    return seasonal_decompose(s, model=mode, period=period, extrapolate_trend="freq")


def daily_returns(series: pd.Series) -> ReturnsSummary:
    """Compute simple + log daily returns and distributional statistics.

    VaR is reported as the *quantile of returns* (a negative number for the
    loss tail). A 95% VaR of -0.04 means: "on the worst 5% of days, you lost
    at least 4%".
    """
    s = _as_datetime_indexed(series)
    pct = s.pct_change().dropna()
    log_ret = np.log(s / s.shift(1)).dropna()

    worst_idx = pct.idxmin()
    best_idx = pct.idxmax()

    return ReturnsSummary(
        returns=pct,
        log_returns=log_ret,
        mean=float(pct.mean()),
        std=float(pct.std()),
        skew=float(pct.skew()),
        kurtosis=float(pct.kurtosis()),
        var_95=float(np.percentile(pct, 5)),
        var_99=float(np.percentile(pct, 1)),
        worst_day=(worst_idx, float(pct.loc[worst_idx])),
        best_day=(best_idx, float(pct.loc[best_idx])),
    )


def adf_test(series: pd.Series, autolag: str = "AIC") -> ADFResult:
    """Augmented Dickey–Fuller test for stationarity.

    H0: unit root is present (series is non-stationary).
    H1: series is stationary around a constant.
    We report the 5% critical value as the default decision threshold.
    """
    s = _as_floats(series)
    stat, pvalue, lags, nobs, crit, _ = adfuller(s, autolag=autolag)
    return ADFResult(
        statistic=float(stat),
        pvalue=float(pvalue),
        lags_used=int(lags),
        nobs=int(nobs),
        critical_values={k: float(v) for k, v in crit.items()},
        is_stationary_5pct=bool(pvalue < 0.05),
    )


def acf_pacf(
    series: pd.Series,
    nlags: int = 40,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """ACF and PACF with confidence bands (Bartlett / Yule-Walker).

    ``alpha`` is the significance level — 0.05 → 95% bands at ±1.96/sqrt(n).
    Returns arrays keyed ``acf``, ``acf_ci``, ``pacf``, ``pacf_ci`` where ci
    arrays are shape (nlags+1, 2) holding lower and upper bounds.
    """
    s = _as_floats(series)
    acf_vals, acf_ci = acf(s, nlags=nlags, alpha=alpha, fft=True)
    pacf_vals, pacf_ci = pacf(s, nlags=nlags, alpha=alpha, method="ywm")
    return {
        "acf": acf_vals,
        "acf_ci": acf_ci,
        "pacf": pacf_vals,
        "pacf_ci": pacf_ci,
    }


def rolling_volatility(
    series: pd.Series,
    windows: tuple[int, ...] = (7, 30),
) -> pd.DataFrame:
    """Rolling standard deviation of daily returns, per window size.

    Returns are derived from ``series`` via ``pct_change`` and the std is taken
    with ``ddof=0`` for stability on short windows. Output index matches
    ``series`` (NaN for the first ``max(windows)`` rows).
    """
    s = _as_datetime_indexed(series)
    ret = s.pct_change()
    out = pd.DataFrame(index=s.index)
    for w in windows:
        out[f"vol_{w}d"] = ret.rolling(w).std(ddof=0)
    return out
