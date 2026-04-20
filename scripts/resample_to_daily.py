"""Resample a 1-minute BTC OHLCV CSV to daily OHLCV.

Usage:
    uv run python scripts/resample_to_daily.py <input.csv> [<output.csv>]

If output path is omitted, writes to data/processed/<input_stem>_daily.csv.

The script is memory-conscious: it reads the input in chunks and resamples each
chunk to daily bars, then combines. A 500 MB 1-minute CSV reduces to ~200 KB
daily, so combining is cheap; the peak memory is one chunk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

CHUNK_ROWS = 1_000_000
DATE_COL_CANDIDATES = ("Open time", "Close time", "Timestamp", "Date", "date", "time")
OHLC_AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


def _pick_date_col(columns: list[str]) -> str:
    for c in DATE_COL_CANDIDATES:
        if c in columns:
            return c
    lc = {c.lower(): c for c in columns}
    for c in DATE_COL_CANDIDATES:
        if c.lower() in lc:
            return lc[c.lower()]
    raise SystemExit(
        f"Could not find a date column. Looked for any of {DATE_COL_CANDIDATES}. "
        f"Got: {columns}"
    )


def _resample_chunk(chunk: pd.DataFrame, date_col: str) -> pd.DataFrame:
    chunk[date_col] = pd.to_datetime(chunk[date_col], errors="coerce")
    chunk = chunk.dropna(subset=[date_col])
    cols = [c for c in OHLC_AGG if c in chunk.columns]
    agg = {c: OHLC_AGG[c] for c in cols}
    return chunk.set_index(date_col)[cols].resample("D").agg(agg)


def resample_file(in_path: Path, out_path: Path) -> tuple[int, int, pd.Timestamp, pd.Timestamp]:
    header = pd.read_csv(in_path, nrows=0)
    date_col = _pick_date_col(list(header.columns))
    print(f"Input:     {in_path} ({in_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Date col:  {date_col!r}")
    print(f"Columns:   {list(header.columns)}")

    daily_parts: list[pd.DataFrame] = []
    rows_in = 0
    reader = pd.read_csv(in_path, chunksize=CHUNK_ROWS)
    for i, chunk in enumerate(reader, 1):
        rows_in += len(chunk)
        part = _resample_chunk(chunk, date_col)
        daily_parts.append(part)
        print(f"  chunk {i:>2}: {len(chunk):>8,} rows → {len(part):>5,} daily bars "
              f"(running total in: {rows_in:>10,})")

    combined = pd.concat(daily_parts)
    # Chunk boundaries may split a day across two parts; re-aggregate.
    daily = combined.groupby(level=0).agg(
        {c: OHLC_AGG[c] for c in combined.columns}
    ).sort_index()
    daily = daily.rename_axis("Date").reset_index()

    # Drop trailing NaN rows from empty-volume days or chunk edges.
    daily = daily.dropna(subset=["Close"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_path, index=False)

    print()
    print(f"Output:    {out_path}")
    print(f"Rows in:   {rows_in:>10,}")
    print(f"Rows out:  {len(daily):>10,}")
    print(f"Range:     {daily['Date'].min().date()} → {daily['Date'].max().date()}")
    print(f"Size:      {out_path.stat().st_size / 1e3:.1f} KB")
    return rows_in, len(daily), daily["Date"].min(), daily["Date"].max()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    p.add_argument("input", type=Path, help="Path to the 1-minute OHLCV CSV")
    p.add_argument("output", type=Path, nargs="?", default=None, help="Output CSV path")
    args = p.parse_args(argv)

    in_path: Path = args.input.resolve()
    if not in_path.exists():
        print(f"error: input file not found: {in_path}", file=sys.stderr)
        return 2

    if args.output is None:
        repo_root = Path(__file__).resolve().parent.parent
        out_path = repo_root / "data" / "processed" / f"{in_path.stem}_daily.csv"
    else:
        out_path = args.output.resolve()

    resample_file(in_path, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
