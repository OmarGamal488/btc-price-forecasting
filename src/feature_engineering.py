"""Feature engineering for BTC daily OHLCV (§4 of the project doc).

Produces the feature set prescribed by §4 plus cyclical calendar encodings:
- lag_1, lag_7, lag_14, lag_30 of Close
- rolling_mean_7, rolling_mean_30, rolling_std_7, rolling_std_30 of Close
- daily_return, log_return
- sma_20, ema_12, ema_26 of Close
- price_range = High - Low (same-timestamp, no shift — it's known by day-end)
- day_of_week, month (calendar, integer form, same-timestamp)
- dow_sin, dow_cos, month_sin, month_cos (cyclical encodings of the above)

Leakage prevention
------------------
All features derived from the Close price use ``.shift(1)`` so the lookback
window ends at t-1 and does NOT include the current day. Without this, lag_1
would equal Close[t] (trivially perfect prediction); rolling_mean_7 would
average Close[t-6..t] which includes the target; etc.

Calendar features and price_range are same-timestamp and safe as-is (by the
time we forecast the day's Close, the day's High/Low/Volume and the calendar
are already known).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# The feature set prescribed by the doc, in the order it should be returned.
# Cyclical calendar encodings (*_sin / *_cos) follow the integer versions —
# integer encoding is kept alongside so the existing tests and any linear
# model that wants a plain ordinal can still see it.
FEATURE_ORDER: tuple[str, ...] = (
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_mean_7", "rolling_mean_30",
    "rolling_std_7", "rolling_std_30",
    "daily_return", "log_return",
    "sma_20", "ema_12", "ema_26",
    "price_range",
    "day_of_week", "month",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
)

LAGS: tuple[int, ...] = (1, 7, 14, 30)
ROLLING_WINDOWS: tuple[int, ...] = (7, 30)
SMA_WINDOW: int = 20
EMA_SPANS: tuple[int, ...] = (12, 26)

# Longest lookback window — needed to know how many rows will be NaN at the head.
LONGEST_LOOKBACK: int = max(max(LAGS), max(ROLLING_WINDOWS), SMA_WINDOW, max(EMA_SPANS))


@dataclass
class FeatureMetadata:
    """Metadata describing the engineered feature matrix."""

    feature_names: list[str]
    longest_lookback: int
    rows_before: int
    rows_after: int
    rows_dropped_nan: int
    has_price_range: bool
    warnings: list[str] = field(default_factory=list)


def engineer_features(
    df: pd.DataFrame,
    target_col: str = "close",
    drop_nan: bool = True,
) -> tuple[pd.DataFrame, FeatureMetadata]:
    """Build the full §4 feature matrix from a cleaned OHLCV DataFrame.

    Input must come from ``data_cleaning.clean`` — it has lowercase columns and
    a parsed ``date`` column. ``target_col`` defaults to ``"close"`` per the
    doc. The returned frame contains ``date``, ``y`` (copy of target), the
    engineered features, and preserves any extra raw columns for later tabs.

    Parameters
    ----------
    drop_nan
        If True (default), rows where any engineered feature is NaN are
        dropped. The head of the series has NaN for the first
        ``longest_lookback`` rows; the rest is clean.
    """
    if "date" not in df.columns:
        raise ValueError("input must have a 'date' column (expected from clean()).")
    if target_col not in df.columns:
        raise ValueError(f"target column {target_col!r} not in data: {sorted(df.columns)}")

    work = df.copy()
    warnings: list[str] = []
    rows_before = len(work)
    y_raw = work[target_col].astype(float)

    # Past-only source series for every lookback feature.
    past = y_raw.shift(1)

    # --- Lag features ---
    # lag_N[t] = Close[t-N]. Since `past` is already shift(1), we need to
    # shift by N-1 more to land on t-N.
    for n in LAGS:
        work[f"lag_{n}"] = y_raw.shift(n)

    # --- Rolling mean/std on past only (shift then roll) ---
    for w in ROLLING_WINDOWS:
        work[f"rolling_mean_{w}"] = past.rolling(window=w).mean()
        work[f"rolling_std_{w}"] = past.rolling(window=w).std(ddof=1)

    # --- Returns ---
    # daily_return[t] = (Close[t] - Close[t-1]) / Close[t-1] — uses current Close by
    # definition; this is a derived *observation*, not a lookback feature.
    # For leakage safety when feeding to forecasting models, we shift by 1.
    simple_ret = y_raw.pct_change()
    log_ret = np.log(y_raw / y_raw.shift(1))
    work["daily_return"] = simple_ret.shift(1)
    work["log_return"] = log_ret.shift(1)

    # --- Technical indicators (features: shifted; for chart overlays, see
    # tabs/tab_features.py which recomputes unshifted versions for display) ---
    work["sma_20"] = past.rolling(window=SMA_WINDOW).mean()
    for span in EMA_SPANS:
        # adjust=False gives the recursive EMA definition traders expect.
        work[f"ema_{span}"] = past.ewm(span=span, adjust=False).mean()

    # --- price_range — same-timestamp; known by day-end ---
    has_price_range = {"high", "low"}.issubset(work.columns)
    if has_price_range:
        work["price_range"] = (work["high"].astype(float) - work["low"].astype(float))
    else:
        work["price_range"] = np.nan
        warnings.append("high/low columns missing — price_range filled with NaN.")

    # --- Calendar features ---
    # Raw ordinals (0..6 for dow, 1..12 for month) — backward-compatible.
    dow = work["date"].dt.dayofweek.astype("int16")
    mo = work["date"].dt.month.astype("int16")
    work["day_of_week"] = dow
    work["month"] = mo

    # Cyclical encoding. Raw integers let a tree learn splits at "Wednesday"
    # or "December" but treat December (12) and January (1) as ~11 apart;
    # sin/cos pair wraps them around the unit circle so December-January are
    # adjacent, matching real-world calendar continuity. Periods: 7 for dow,
    # 12 for month.
    work["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    work["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    work["month_sin"] = np.sin(2.0 * np.pi * mo / 12.0)
    work["month_cos"] = np.cos(2.0 * np.pi * mo / 12.0)

    # --- Assign target ---
    work["y"] = y_raw

    # Drop NaN rows from the head introduced by lookbacks.
    rows_dropped = 0
    if drop_nan:
        _never_nan = {"day_of_week", "month", "dow_sin", "dow_cos", "month_sin", "month_cos"}
        feature_cols_needing_drop = [
            c for c in FEATURE_ORDER
            if c in work.columns and c not in _never_nan and not (
                c == "price_range" and not has_price_range
            )
        ]
        mask = work[feature_cols_needing_drop].isna().any(axis=1)
        rows_dropped = int(mask.sum())
        work = work.loc[~mask].reset_index(drop=True)

    meta = FeatureMetadata(
        feature_names=list(FEATURE_ORDER),
        longest_lookback=LONGEST_LOOKBACK,
        rows_before=rows_before,
        rows_after=len(work),
        rows_dropped_nan=rows_dropped,
        has_price_range=has_price_range,
        warnings=warnings,
    )
    return work, meta


def display_moving_averages(
    close: pd.Series,
    sma_windows: tuple[int, ...] = (),
    ema_spans: tuple[int, ...] = (),
) -> pd.DataFrame:
    """Unshifted moving averages for chart display.

    Distinct from the *features* produced by ``engineer_features`` — those
    are shifted by 1 for leakage safety. This helper is used only by the
    Feature Engineering tab to draw overlays on the price chart, where the
    trader-convention is to include the current day.
    """
    out = pd.DataFrame(index=close.index)
    for w in sma_windows:
        out[f"SMA_{w}"] = close.rolling(window=w).mean()
    for span in ema_spans:
        out[f"EMA_{span}"] = close.ewm(span=span, adjust=False).mean()
    return out
