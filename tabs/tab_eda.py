"""EDA & Statistical Analysis tab (§8 Tab 1 of the project doc).

Renders:
  - seasonal decomposition (trend / seasonal / residual) with mode + period controls
  - daily returns histogram with 95% / 99% VaR lines + summary stats
  - rolling volatility (7-day and 30-day std of returns)
  - ADF stationarity test result card with interpretation
  - ACF and PACF plots with ARIMA order-selection guidance

All visuals use Plotly (required by assignment).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.eda import (
    acf_pacf,
    adf_test,
    daily_returns,
    decompose,
    rolling_volatility,
)

PERIOD_CHOICES = {"Weekly (7)": 7, "Monthly (30)": 30, "Yearly (365)": 365}


def _daily_series(df: pd.DataFrame) -> pd.Series:
    """Extract the target series as a DatetimeIndex-ed pd.Series from cleaned df."""
    s = pd.Series(df["y"].to_numpy(), index=pd.DatetimeIndex(df["date"]), name="y")
    # Decomposition and ACF/PACF assume a regular daily frequency; reindex + ffill
    # any single-day gaps so statsmodels does not complain.
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full_idx).ffill().rename_axis("date")


@st.cache_data(show_spinner=False)
def _cached_decompose(values: np.ndarray, index_ns: np.ndarray, period: int, mode: str):
    series = pd.Series(values, index=pd.to_datetime(index_ns))
    return decompose(series, period=period, mode=mode)


# cache_resource (not cache_data) because the returned dataclasses contain
# dicts / pandas objects that Streamlit's cache_data serializer rejects.
# These results are read-only so the shared-instance semantics of
# cache_resource are fine.
@st.cache_resource(show_spinner=False)
def _cached_adf(values: np.ndarray):
    return adf_test(pd.Series(values, index=pd.RangeIndex(len(values))))


@st.cache_resource(show_spinner=False)
def _cached_acf_pacf(values: np.ndarray, nlags: int):
    return acf_pacf(pd.Series(values, index=pd.RangeIndex(len(values))), nlags=nlags)


def _plot_decomposition(result, title: str) -> go.Figure:
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("Observed", "Trend", "Seasonal", "Residual"),
        vertical_spacing=0.04,
    )
    fig.add_trace(go.Scatter(x=result.observed.index, y=result.observed, name="Observed", line=dict(color="#4B9CD3")), row=1, col=1)
    fig.add_trace(go.Scatter(x=result.trend.index, y=result.trend, name="Trend", line=dict(color="#F39C12")), row=2, col=1)
    fig.add_trace(go.Scatter(x=result.seasonal.index, y=result.seasonal, name="Seasonal", line=dict(color="#27AE60")), row=3, col=1)
    fig.add_trace(go.Scatter(x=result.resid.index, y=result.resid, name="Residual", mode="markers", marker=dict(size=3, color="#E74C3C")), row=4, col=1)
    fig.update_layout(
        height=600,
        showlegend=False,
        margin=dict(t=60, l=40, r=40, b=40),
        title=title,
    )
    return fig


def _plot_returns_hist(summary) -> go.Figure:
    r = summary.returns
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=r,
            nbinsx=80,
            name="Daily returns",
            marker_color="#4B9CD3",
            opacity=0.85,
        )
    )
    # VaR vertical lines. Annotations are stacked at distinct y-heights
    # (paper coords) so the labels don't overlap each other or the title.
    var_lines = [
        ("VaR 95%", summary.var_95, "#F39C12", 1.08),  # lower label
        ("VaR 99%", summary.var_99, "#E74C3C", 1.18),  # upper label
    ]
    for label, val, color, y_paper in var_lines:
        fig.add_shape(
            type="line", xref="x", yref="paper",
            x0=val, x1=val, y0=0, y1=1,
            line=dict(color=color, width=2, dash="dash"),
        )
        fig.add_annotation(
            x=val, y=y_paper, xref="x", yref="paper",
            text=f"{label}: {val:.2%}",
            showarrow=False,
            font=dict(size=11, color=color),
            xanchor="left",
            bgcolor="rgba(255,255,255,0.6)",
        )
    fig.update_layout(
        height=380,
        title="Daily returns distribution",
        xaxis_title="Daily return",
        yaxis_title="Count",
        # Extra top margin so the two stacked VaR annotations fit above the
        # plot area without colliding with the title.
        margin=dict(t=90, l=40, r=20, b=40),
        bargap=0.02,
    )
    return fig


def _plot_rolling_vol(vol: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    colors = ("#4B9CD3", "#E74C3C", "#27AE60")
    for (col, ser), color in zip(vol.items(), colors, strict=False):
        fig.add_trace(go.Scatter(x=ser.index, y=ser, name=col, line=dict(color=color, width=1.2)))
    fig.update_layout(
        height=360,
        title="Rolling volatility (std of daily returns)",
        yaxis_title="σ of return",
        margin=dict(t=50, l=40, r=20, b=40),
    )
    return fig


def _plot_acf_pacf(vals: dict) -> go.Figure:
    acf_vals = vals["acf"]
    pacf_vals = vals["pacf"]
    acf_ci = vals["acf_ci"]
    pacf_ci = vals["pacf_ci"]
    lags = np.arange(len(acf_vals))

    fig = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"), horizontal_spacing=0.08)
    for col_idx, (vals_arr, ci, color) in enumerate(
        [(acf_vals, acf_ci, "#4B9CD3"), (pacf_vals, pacf_ci, "#F39C12")], start=1
    ):
        fig.add_trace(go.Bar(x=lags, y=vals_arr, marker_color=color, name=f"col{col_idx}"), row=1, col=col_idx)
        # Confidence band: ci returns bounds *around the estimate*; center on zero for visualization.
        upper = ci[:, 1] - vals_arr
        lower = ci[:, 0] - vals_arr
        fig.add_trace(
            go.Scatter(x=lags, y=upper, line=dict(color="rgba(0,0,0,0)"), showlegend=False),
            row=1, col=col_idx,
        )
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=lower,
                fill="tonexty",
                fillcolor="rgba(120,120,120,0.25)",
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=False,
            ),
            row=1, col=col_idx,
        )
    fig.update_layout(
        height=360,
        showlegend=False,
        margin=dict(t=50, l=40, r=20, b=40),
    )
    fig.update_xaxes(title_text="Lag", row=1, col=1)
    fig.update_xaxes(title_text="Lag", row=1, col=2)
    return fig


def render() -> None:
    st.subheader("EDA & Statistical Analysis")

    df = st.session_state.get("df_clean")
    if df is None:
        st.info("Upload and clean a CSV from the sidebar to see EDA.")
        return

    series = _daily_series(df)
    values = series.to_numpy()
    index_ns = series.index.asi8  # int64 ns for cache-stable hashing

    # --- Controls ---
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        period_label = st.selectbox(
            "Decomposition period",
            list(PERIOD_CHOICES),
            index=2,  # default Yearly(365) — BTC has no strong seasonality, but this is what the doc uses
        )
    with c2:
        mode = st.radio(
            "Decomposition mode",
            ["additive", "multiplicative"],
            horizontal=True,
            help="Multiplicative requires all-positive values (fine for price).",
        )
    with c3:
        nlags = st.slider("ACF/PACF lags", min_value=20, max_value=60, value=40, step=5)

    period = PERIOD_CHOICES[period_label]

    # --- Seasonal decomposition ---
    try:
        decomp_result = _cached_decompose(values, index_ns, period, mode)
        st.plotly_chart(
            _plot_decomposition(decomp_result, f"{mode.title()} decomposition (period={period})"),
            use_container_width=True,
        )
    except ValueError as exc:
        st.warning(f"Decomposition unavailable: {exc}")

    st.divider()

    # --- Returns + rolling vol (side by side) ---
    rsum = daily_returns(series)
    vol = rolling_volatility(series, windows=(7, 30))

    mcols = st.columns(5)
    mcols[0].metric("Mean daily return", f"{rsum.mean:.2%}")
    mcols[1].metric("Std (daily)", f"{rsum.std:.2%}")
    mcols[2].metric("Skew", f"{rsum.skew:.2f}")
    mcols[3].metric("Excess kurtosis", f"{rsum.kurtosis:.2f}", help="> 3 indicates fat tails (more extreme moves than Gaussian)")
    mcols[4].metric("Worst day", f"{rsum.worst_day[1]:.2%}", help=str(rsum.worst_day[0].date()))

    lc, rc = st.columns(2)
    with lc:
        st.plotly_chart(_plot_returns_hist(rsum), use_container_width=True)
    with rc:
        st.plotly_chart(_plot_rolling_vol(vol), use_container_width=True)

    st.caption(
        "Fat tails + kurtosis >> 0 are textbook crypto: big moves happen more often than "
        "a normal distribution predicts. VaR lines mark the 5% and 1% worst-day thresholds."
    )

    st.divider()

    # --- ADF test ---
    adf = _cached_adf(values)
    st.markdown("### Augmented Dickey–Fuller test")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Test statistic", f"{adf.statistic:.4f}")
    a2.metric("p-value", f"{adf.pvalue:.4g}")
    a3.metric("Lags used", str(adf.lags_used))
    a4.metric("Obs", f"{adf.nobs:,}")

    verdict_color = "green" if adf.is_stationary_5pct else "red"
    st.markdown(
        f"**Verdict (α=0.05):** :{verdict_color}[{adf.verdict}] — critical values: "
        + ", ".join(f"{k}: {v:.3f}" for k, v in adf.critical_values.items())
    )
    st.divider()

    # --- ACF / PACF ---
    ac = _cached_acf_pacf(values, nlags)
    st.markdown("### ACF / PACF")
    st.plotly_chart(_plot_acf_pacf(ac), use_container_width=True)
