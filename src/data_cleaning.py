"""Cleaning pipeline for ingested BTC OHLCV data.

Runs the full §3.1–3.6 checklist from the project documentation:
date parsing, chronological sort, gap handling, price column selection,
volume handling, and five validation rules.

All functions are pure and operate on/return a ``pandas.DataFrame``. The
Streamlit layer (``app.py``) calls ``clean`` once per upload and stashes the
result in ``st.session_state``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd

PriceCol = Literal["Close", "Open", "High", "Low"]
GapStrategy = Literal["leave", "fill"]

MIN_ROWS = 365


class ValidationError(ValueError):
    """Raised when the cleaned data fails a §3.6 validation check."""


@dataclass
class CleaningReport:
    """Metadata about what `clean` did — surfaced in the Streamlit UI."""

    rows_in: int
    rows_out: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    gaps_detected: int
    gap_strategy: GapStrategy
    volume_logged: bool
    duplicates_dropped: int
    reversed_to_ascending: bool
    resampled_to_daily: bool = False
    original_granularity: str = "daily"
    warnings: list[str] = field(default_factory=list)


def _format_granularity(median_dt: pd.Timedelta) -> str:
    """Human-readable granularity label from a median-Δt Timedelta."""
    s = median_dt.total_seconds()
    if s < 60:
        return f"{int(round(s))}s"
    if s < 3600:
        minutes = s / 60
        return f"{int(round(minutes))}min" if abs(minutes - round(minutes)) < 0.1 else f"{minutes:.1f}min"
    if s < 20 * 3600:
        hours = s / 3600
        return f"{int(round(hours))}h" if abs(hours - round(hours)) < 0.1 else f"{hours:.1f}h"
    days = s / 86400
    return f"{int(round(days))}d" if abs(days - round(days)) < 0.1 else f"{days:.1f}d"


def _resample_ohlcv_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate an OHLCV frame to daily bars.

    Open = first of day, High = max, Low = min, Close = last, Volume = sum.
    The frame must have a ``date`` column already parsed to datetime.
    """
    agg_map = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg_map["volume"] = "sum"
    if "market_cap" in df.columns:
        agg_map["market_cap"] = "last"
    cols = [c for c in agg_map if c in df.columns]
    daily = (
        df.set_index("date")[cols]
        .resample("D")
        .agg({c: agg_map[c] for c in cols})
        .dropna(subset=["close"])
        .reset_index()
    )
    return daily


def _parse_dates(s: pd.Series) -> pd.Series:
    """Parse a heterogeneous date column.

    Handles (in order): pandas auto-detection of strings, Unix epoch seconds,
    Unix epoch milliseconds. Raises ValidationError with a preview if nothing
    parses cleanly.
    """
    if pd.api.types.is_numeric_dtype(s):
        values = s.astype("int64")
        # Seconds (~1e9 for dates in 2001–2033) vs ms (~1e12).
        unit = "ms" if values.abs().median() > 1e11 else "s"
        parsed = pd.to_datetime(values, unit=unit, errors="coerce", utc=True).dt.tz_localize(None)
    else:
        parsed = pd.to_datetime(s, errors="coerce", format="mixed")

    if parsed.isna().all():
        preview = s.head(5).to_list()
        raise ValidationError(
            f"Could not parse any dates. First 5 values: {preview}. "
            "Expected YYYY-MM-DD, Unix epoch, MM/DD/YYYY, or DD-Mon-YY."
        )
    if parsed.isna().any():
        # Partial failure: keep what we can; the caller decides whether to drop.
        pass
    return parsed


def _ohlc_consistency_mask(df: pd.DataFrame) -> pd.Series:
    """Row-wise OHLC consistency: High >= max(Open, Close) and Low <= min(Open, Close)."""
    if not {"open", "close", "high", "low"}.issubset(df.columns):
        # Can't check if we don't have all four; treat as consistent.
        return pd.Series(True, index=df.index)
    oc_max = df[["open", "close"]].max(axis=1)
    oc_min = df[["open", "close"]].min(axis=1)
    # Allow a tiny tolerance for float rounding in sourced CSVs.
    tol = 1e-6
    return (df["high"] + tol >= oc_max) & (df["low"] - tol <= oc_min)


def clean(
    df: pd.DataFrame,
    price_col: PriceCol = "Close",
    gap_strategy: GapStrategy = "leave",
    min_rows: int = MIN_ROWS,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean an ingested OHLCV frame and produce a report.

    The input is expected to come from ``data_ingestion.load_csv`` — columns
    are already lowercased and contain at minimum ``date`` and ``close``.

    Parameters
    ----------
    price_col
        Which price to treat as the forecast target. Assigned to a ``y`` column
        in the returned frame (in addition to the original OHLC columns).
    gap_strategy
        ``"leave"`` — preserve irregular spacing (Prophet handles this).
        ``"fill"`` — reindex to a daily calendar and forward-fill prices.
    min_rows
        Fails fast if the cleaned frame has fewer rows than this.
    """
    if "date" not in df.columns:
        raise ValidationError("Ingested frame has no 'date' column.")
    if "close" not in df.columns:
        raise ValidationError("Ingested frame has no 'close' column.")

    target_key = price_col.lower()
    if target_key not in df.columns:
        raise ValidationError(
            f"Requested price column {price_col!r} not in data. "
            f"Available: {sorted(df.columns)}"
        )

    work = df.copy()
    warnings: list[str] = []
    rows_in = len(work)

    # §3.1 — parse dates.
    work["date"] = _parse_dates(work["date"])
    unparseable = work["date"].isna().sum()
    if unparseable:
        warnings.append(f"Dropped {unparseable} rows with unparseable dates.")
        work = work.dropna(subset=["date"]).reset_index(drop=True)

    # §3.2 — chronological sort.
    reversed_ = False
    if not work["date"].is_monotonic_increasing:
        if work["date"].is_monotonic_decreasing:
            reversed_ = True
        work = work.sort_values("date", kind="stable").reset_index(drop=True)

    # Future dates check (§3.6 rule 2).
    today = pd.Timestamp(datetime.utcnow().date())
    future = work["date"] > today
    if future.any():
        warnings.append(f"Dropped {int(future.sum())} rows with dates in the future.")
        work = work.loc[~future].reset_index(drop=True)

    # §3.3b — auto-resample sub-daily data to daily OHLCV bars.
    # The project (§2) assumes daily granularity; minute/hourly data breaks
    # Plotly message limits and makes every model infeasible to train.
    resampled_to_daily = False
    original_granularity = "daily"
    if len(work) >= 2:
        median_dt = work["date"].diff().dropna().median()
        original_granularity = _format_granularity(median_dt)
        if median_dt < pd.Timedelta(hours=20):
            rows_before_resample = len(work)
            work = _resample_ohlcv_to_daily(work)
            resampled_to_daily = True
            warnings.append(
                f"Detected {original_granularity} granularity; auto-resampled to daily OHLCV "
                f"({rows_before_resample:,} → {len(work):,} rows)."
            )

    # Duplicates (§3.6 rule 5) — keep last occurrence per doc.
    dup_mask = work["date"].duplicated(keep="last")
    duplicates_dropped = int(dup_mask.sum())
    if duplicates_dropped:
        work = work.loc[~dup_mask].reset_index(drop=True)

    # Coerce price columns to numeric.
    price_cols = [c for c in ("open", "high", "low", "close") if c in work.columns]
    for col in price_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    nan_rows = work[price_cols].isna().any(axis=1)
    if nan_rows.any():
        warnings.append(f"Dropped {int(nan_rows.sum())} rows with non-numeric prices.")
        work = work.loc[~nan_rows].reset_index(drop=True)

    # §3.6 rule 3 — positive prices.
    non_positive = (work[price_cols] <= 0).any(axis=1)
    if non_positive.any():
        raise ValidationError(
            f"{int(non_positive.sum())} rows have non-positive OHLC prices. "
            f"First offending date: {work.loc[non_positive, 'date'].iloc[0]}."
        )

    # §3.6 rule 4 — OHLC consistency.
    consistent = _ohlc_consistency_mask(work)
    if not consistent.all():
        bad = int((~consistent).sum())
        raise ValidationError(
            f"{bad} rows violate OHLC consistency (High < max(Open, Close) "
            f"or Low > min(Open, Close)). First offending date: "
            f"{work.loc[~consistent, 'date'].iloc[0]}."
        )

    # §3.3 — handle missing trading days.
    full_range = pd.date_range(work["date"].min(), work["date"].max(), freq="D")
    gaps_detected = len(full_range) - len(work)

    if gap_strategy == "fill" and gaps_detected > 0:
        indexed = work.set_index("date").reindex(full_range)
        for col in price_cols:
            indexed[col] = indexed[col].ffill()
        if "volume" in indexed.columns:
            indexed["volume"] = indexed["volume"].fillna(0)
        if "market_cap" in indexed.columns:
            indexed["market_cap"] = indexed["market_cap"].ffill()
        work = indexed.rename_axis("date").reset_index()

    # §3.5 — volume handling.
    volume_logged = False
    if "volume" in work.columns:
        vol = pd.to_numeric(work["volume"], errors="coerce").fillna(0)
        if (vol == 0).all() or vol.isna().all():
            work = work.drop(columns=["volume"])
            warnings.append("Dropped 'volume' column: all zero or missing.")
        else:
            # Apply log1p if the distribution has extreme tails (skew > 5).
            nonzero = vol[vol > 0]
            if len(nonzero) > 10 and nonzero.skew() > 5:
                work["volume"] = np.log1p(vol)
                volume_logged = True
                warnings.append("Applied log1p to 'volume' (heavy-tailed distribution).")
            else:
                work["volume"] = vol

    # §3.4 — assign target.
    work["y"] = work[target_key]

    # §3.6 rule 1 — minimum rows.
    if len(work) < min_rows:
        raise ValidationError(
            f"After cleaning, only {len(work)} rows remain; need at least "
            f"{min_rows} for meaningful forecasting."
        )

    report = CleaningReport(
        rows_in=rows_in,
        rows_out=len(work),
        date_min=work["date"].min(),
        date_max=work["date"].max(),
        gaps_detected=gaps_detected,
        gap_strategy=gap_strategy,
        volume_logged=volume_logged,
        duplicates_dropped=duplicates_dropped,
        reversed_to_ascending=reversed_,
        resampled_to_daily=resampled_to_daily,
        original_granularity=original_granularity,
        warnings=warnings,
    )
    return work.reset_index(drop=True), report
