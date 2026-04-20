"""Kaggle BTC CSV ingestion.

Reads an uploaded CSV (or local path), detects the date column and the OHLCV
columns by name, returns a raw DataFrame with canonical column names.
All cleaning / validation happens downstream in `data_cleaning.clean`.

Fast path for the project's dataset
-----------------------------------
The files in ``data/raw/`` are the Kaggle "BTCUSD 1m" dataset by Paul Matinez:
9 files of 1-minute OHLCV, two schema variants. The fast path recognises both
variants up front and bypasses alias search. Generic alias matching remains
the fallback for any other Kaggle BTC dataset.

Variant A — Combined Index (6 cols):
    Open time, Volume, Open, High, Low, Close

Variant B — per-exchange Binance format (12 cols):
    Open time, Open, High, Low, Close, Volume, Close time,
    Quote asset volume, Number of trades,
    Taker buy base asset volume, Taker buy quote asset volume, Ignore

Filenames follow ``BTCUSD_1m_<Exchange>.csv`` — we parse the exchange
identifier and stash it on the returned frame's ``.attrs`` for the UI.
"""

from __future__ import annotations

import re
from io import BytesIO, StringIO
from pathlib import Path
from typing import IO

import pandas as pd

DATE_ALIASES = (
    "date",
    "timestamp",
    "time",
    "datetime",
    "day",
    "open_time",
    "close_time",
    "unix",
    "unix_timestamp",
)
PRICE_ALIASES = {
    "open": ("open",),
    "high": ("high",),
    "low": ("low",),
    "close": ("close", "price", "closing_price", "close_price"),
    "volume": ("volume", "vol", "volume_(btc)", "volume_(usd)", "volume_btc", "volume_usd"),
    "market_cap": ("market_cap", "marketcap", "market cap"),
}

# --- Known Kaggle-1m-BTC schema variants -----------------------------------
_KAGGLE_1M_COLS_COMBINED: frozenset[str] = frozenset(
    {"Open time", "Volume", "Open", "High", "Low", "Close"}
)
_KAGGLE_1M_COLS_BINANCE: frozenset[str] = frozenset({
    "Open time", "Open", "High", "Low", "Close", "Volume",
    "Close time", "Quote asset volume", "Number of trades",
    "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore",
})
# Binance-format extras that are irrelevant for forecasting — we drop them
# explicitly so downstream code never sees them.
_BINANCE_EXTRAS: tuple[str, ...] = (
    "Close time", "Quote asset volume", "Number of trades",
    "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore",
)
_FILENAME_PATTERN = re.compile(r"BTCUSD_1m_([A-Za-z]+)", re.IGNORECASE)


class IngestionError(ValueError):
    """Raised when the uploaded CSV cannot be parsed into a usable schema."""


def _read(source: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        return pd.read_csv(source)
    # Streamlit UploadedFile exposes a `.read()` returning bytes; pass directly.
    if hasattr(source, "read"):
        try:
            return pd.read_csv(source)
        except Exception:
            source.seek(0)
            data = source.read()
            buf: IO = BytesIO(data) if isinstance(data, bytes) else StringIO(data)
            return pd.read_csv(buf)
    raise IngestionError(f"Unsupported source type: {type(source)!r}")


def _find_date_col(columns: list[str]) -> str | None:
    # Normalize spaces/dashes to underscores so "Open time" and "open-time" match.
    norm = {c.lower().strip().replace(" ", "_").replace("-", "_"): c for c in columns}
    for alias in DATE_ALIASES:
        if alias in norm:
            return norm[alias]
    return None


def _find_price_cols(columns: list[str]) -> dict[str, str]:
    lower = {c.lower().strip().replace(" ", "_"): c for c in columns}
    found: dict[str, str] = {}
    for canonical, aliases in PRICE_ALIASES.items():
        for alias in aliases:
            if alias in lower:
                found[canonical] = lower[alias]
                break
    return found


def _source_name(source: str | Path | IO[bytes] | IO[str]) -> str | None:
    """Best-effort filename extraction from a CSV source.

    Handles str/Path directly; Streamlit ``UploadedFile`` exposes ``.name``.
    """
    if isinstance(source, (str, Path)):
        return Path(source).name
    return getattr(source, "name", None)


def _detect_exchange(source_name: str | None) -> str | None:
    """Extract exchange from ``BTCUSD_1m_<Exchange>.csv``; None otherwise."""
    if not source_name:
        return None
    m = _FILENAME_PATTERN.search(source_name)
    return m.group(1) if m else None


def _is_kaggle_1m_schema(cols: list[str]) -> str | None:
    """Return the schema variant name if cols match a known Kaggle 1m layout."""
    s = frozenset(cols)
    if s == _KAGGLE_1M_COLS_COMBINED:
        return "combined_index"
    if s == _KAGGLE_1M_COLS_BINANCE:
        return "binance_klines"
    return None


def _load_kaggle_1m(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Fast path: known schema → direct rename, drop Binance extras cleanly."""
    # Drop the Binance klines extras up front if present.
    to_drop = [c for c in _BINANCE_EXTRAS if c in df.columns]
    if to_drop:
        df = df.drop(columns=to_drop)
    # The remaining columns are always {Open time, Open, High, Low, Close, Volume}.
    rename = {
        "Open time": "date",
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    }
    out = df.rename(columns=rename)
    # Canonical column order.
    out = out[["date", "open", "high", "low", "close", "volume"]].copy()
    out.attrs["schema_variant"] = variant
    out.attrs["fast_path"] = True
    return out


def load_csv(source: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Load a Kaggle-style BTC CSV and normalise column names.

    Fast path for the project's known schemas (see module docstring); generic
    alias matching as fallback for other Kaggle BTC datasets.

    Returns a DataFrame with a ``date`` column (unparsed — parsing happens in
    ``data_cleaning.clean``) plus whichever of ``open``, ``high``, ``low``,
    ``close``, ``volume``, ``market_cap`` were detected. Metadata (the
    detected exchange + schema variant) is attached to ``df.attrs``.

    Raises
    ------
    IngestionError
        If the CSV is unreadable, has no date column, or no Close price column.
    """
    try:
        df = _read(source)
    except Exception as exc:  # pd.errors.EmptyDataError, ParserError, etc.
        raise IngestionError(f"Could not read CSV: {exc}") from exc

    if df.empty:
        raise IngestionError("CSV contains no rows.")

    source_name = _source_name(source)
    exchange = _detect_exchange(source_name)
    cols = list(df.columns)

    # --- Fast path: known Kaggle 1m schema ---------------------------------
    variant = _is_kaggle_1m_schema(cols)
    if variant is not None:
        out = _load_kaggle_1m(df, variant)
        if exchange:
            out.attrs["exchange"] = exchange
        if source_name:
            out.attrs["source_name"] = source_name
        return out

    # --- Generic path: alias search ----------------------------------------
    date_col = _find_date_col(cols)
    if date_col is None:
        raise IngestionError(
            "Could not find a date column. Expected one of: "
            f"{', '.join(DATE_ALIASES)}. Got: {cols}"
        )

    price_map = _find_price_cols(cols)
    if "close" not in price_map:
        raise IngestionError(
            "Could not find a Close price column. "
            f"Looked for any of: {PRICE_ALIASES['close']}. Got: {cols}"
        )

    rename = {date_col: "date", **{src: canon for canon, src in price_map.items()}}
    out = df[[date_col, *price_map.values()]].rename(columns=rename).copy()
    out.attrs["fast_path"] = False
    if exchange:
        out.attrs["exchange"] = exchange
    if source_name:
        out.attrs["source_name"] = source_name
    return out
