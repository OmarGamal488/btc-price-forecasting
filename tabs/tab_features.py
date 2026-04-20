"""Feature Engineering tab (§8 Tab 2 of the project doc).

Renders:
  - Price chart with user-toggleable SMA/EMA overlays (unshifted — display only)
  - Correlation heatmap of engineered features vs target price
  - Per-feature explorer: time series + scatter vs target with R²
  - Lag explorer: scatter of Close[t-N] vs Close[t] with R²

Uses Plotly for all visuals. Shifted features (leakage-safe, for models) live
in ``st.session_state["df_features"]`` so downstream tabs don't re-engineer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.feature_engineering import (
    FEATURE_ORDER,
    display_moving_averages,
    engineer_features,
)


@st.cache_data(show_spinner=False)
def _cached_engineer(df_key: bytes, df: pd.DataFrame):
    """Engineer features. `df_key` is the cache key (bytes of date+close)."""
    return engineer_features(df)


def _df_key(df: pd.DataFrame) -> bytes:
    # Hash stable across reruns: dates + close values as raw bytes.
    return pd.util.hash_pandas_object(df[["date", "close"]], index=False).to_numpy().tobytes()


def _price_chart(df: pd.DataFrame, smas: list[int], emas: list[int]) -> go.Figure:
    date_idx = pd.DatetimeIndex(df["date"])
    close = pd.Series(df["close"].to_numpy(), index=date_idx)
    mas = display_moving_averages(close, sma_windows=tuple(smas), ema_spans=tuple(emas))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close, name="Close", line=dict(color="#4B9CD3", width=1.4)))
    palette = ("#F39C12", "#E74C3C", "#27AE60", "#9B59B6", "#1ABC9C")
    for (col, series), color in zip(mas.items(), palette, strict=False):
        fig.add_trace(go.Scatter(x=series.index, y=series, name=col, line=dict(color=color, width=1.2, dash="dot")))
    fig.update_layout(
        height=430,
        title="BTC Close with moving-average overlays (display-only, unshifted)",
        yaxis_title="USD",
        margin=dict(t=60, l=40, r=20, b=40),
        hovermode="x unified",
    )
    return fig


def _correlation_heatmap(features: pd.DataFrame, feature_cols: list[str]) -> go.Figure:
    corr_cols = ["y", *feature_cols]
    corr = features[corr_cols].corr()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=560,
        title="Correlation matrix (engineered features ↔ target)",
        margin=dict(t=60, l=40, r=20, b=40),
    )
    fig.update_xaxes(side="bottom", tickangle=45)
    return fig


def _r_squared(x: np.ndarray, y: np.ndarray) -> float:
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 3:
        return float("nan")
    # Pearson r^2 = corrcoef ** 2.
    r = np.corrcoef(x[mask], y[mask])[0, 1]
    return float(r * r)


def _feature_scatter(features: pd.DataFrame, feature: str) -> tuple[go.Figure, go.Figure, float]:
    x = features[feature].to_numpy()
    y = features["y"].to_numpy()
    r2 = _r_squared(x, y)

    ts = go.Figure()
    ts.add_trace(go.Scatter(x=features["date"], y=features[feature], name=feature, line=dict(color="#4B9CD3", width=1.1)))
    ts.update_layout(height=300, title=f"{feature} over time", margin=dict(t=50, l=40, r=20, b=40))

    sc = go.Figure()
    # Plain SVG Scatter (not Scattergl) — WebGL is disabled on some browsers
    # / VMs and would render a blank plot with an error banner.
    sc.add_trace(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(size=4, color="#4B9CD3", opacity=0.5),
        name="points",
    ))
    # Least-squares line for visual context.
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() >= 2:
        slope, intercept = np.polyfit(x[mask], y[mask], 1)
        xs = np.linspace(x[mask].min(), x[mask].max(), 50)
        sc.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", line=dict(color="#E74C3C", width=1.5), name="fit"))
    sc.update_layout(
        height=300,
        title=f"{feature} vs target (R² = {r2:.3f})",
        xaxis_title=feature,
        yaxis_title="y (Close)",
        margin=dict(t=50, l=40, r=20, b=40),
        showlegend=False,
    )
    return ts, sc, r2


def _lag_scatter(df: pd.DataFrame, lag: int) -> tuple[go.Figure, float]:
    close = df["close"].astype(float)
    lagged = close.shift(lag)
    mask = ~(lagged.isna() | close.isna())
    x = lagged[mask].to_numpy()
    y = close[mask].to_numpy()
    r2 = _r_squared(x, y)

    fig = go.Figure()
    # SVG Scatter (not Scattergl) — see feature-explorer note above.
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=4, color="#27AE60", opacity=0.5)))
    if len(x) >= 2:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", line=dict(color="#E74C3C", width=1.5)))
    fig.update_layout(
        height=360,
        title=f"Close[t-{lag}] vs Close[t]   (R² = {r2:.3f}, n = {len(x):,})",
        xaxis_title=f"Close[t-{lag}]",
        yaxis_title="Close[t]",
        margin=dict(t=60, l=40, r=20, b=40),
        showlegend=False,
    )
    return fig, r2


def render() -> None:
    st.subheader("Feature Engineering")

    df = st.session_state.get("df_clean")
    if df is None:
        st.info("Upload and clean a CSV from the sidebar to see engineered features.")
        return

    features, meta = _cached_engineer(_df_key(df), df)
    st.session_state["df_features"] = features
    st.session_state["feature_meta"] = meta

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows (clean)", f"{meta.rows_before:,}")
    m2.metric("Rows (features)", f"{meta.rows_after:,}")
    m3.metric("Dropped (NaN head)", f"{meta.rows_dropped_nan:,}", help=f"= longest lookback = {meta.longest_lookback}")
    m4.metric("Features built", len([c for c in FEATURE_ORDER if c in features.columns]))
    if meta.warnings:
        with st.expander(f"{len(meta.warnings)} feature-engineering warning(s)"):
            for w in meta.warnings:
                st.write(f"• {w}")

    st.divider()

    # --- Price chart with sidebar-controlled SMA/EMA overlays ---
    st.markdown("### Price chart with moving-average overlays")
    smas = list(st.session_state.get("sma_periods", [20, 50]))
    emas = list(st.session_state.get("ema_spans", [12, 26]))
    if not smas and not emas:
        st.caption(
            "_No moving averages selected — choose SMA/EMA periods under "
            "**Chart overlays** in the sidebar to add them to the chart._"
        )
    else:
        st.caption(
            f"SMA: {smas or 'none'} • EMA: {emas or 'none'} — "
            f"change these under **Chart overlays** in the sidebar."
        )
    st.plotly_chart(_price_chart(df, smas, emas), use_container_width=True)

    st.divider()

    # --- Correlation heatmap ---
    st.markdown("### Correlation matrix")
    present = [c for c in FEATURE_ORDER if c in features.columns]
    st.plotly_chart(_correlation_heatmap(features, present), use_container_width=True)

    st.divider()

    # --- Per-feature explorer ---
    st.markdown("### Feature explorer")
    fcols = st.columns([1, 3])
    with fcols[0]:
        feature = st.selectbox("Inspect feature", options=present, index=0)
    ts, sc, _ = _feature_scatter(features, feature)
    t1, t2 = st.columns(2)
    with t1:
        st.plotly_chart(ts, use_container_width=True)
    with t2:
        st.plotly_chart(sc, use_container_width=True)

    st.divider()

    # --- Lag explorer ---
    st.markdown("### Lag explorer")
    lag = st.slider("Lag N (days)", min_value=1, max_value=60, value=1)
    fig, r2 = _lag_scatter(df, lag)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Close[t-{lag}] explains {r2:.1%} of the variance in Close[t] under a linear fit. "
        "For a trending random-walk-like series, R² stays near 1 at small lags and drops as N grows."
    )
