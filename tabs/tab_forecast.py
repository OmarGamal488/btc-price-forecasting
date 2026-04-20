"""Forecast tab (minimal version — Phase 6).

Renders the most recent ForecastResult from ``st.session_state["forecast_last"]``
as a Plotly chart: historical price line + forecast line + shaded confidence
band + a vertical marker at the forecast start.

Phase 12 will extend this with multi-model overlay, per-tab SMA/EMA overlays,
a history-window slider, and cutoff annotations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats as scipy_stats

from models.base import ForecastResult

HISTORY_WINDOW_DAYS = 180  # show the last ~6 months for context around the forecast


def _residual_analysis_chart(residuals: pd.Series, lb_lags: int = 30) -> go.Figure:
    """Four-panel residual diagnostic grid.

    Top-left: residuals over time. Top-right: histogram with normal overlay.
    Bottom-left: Q-Q plot. Bottom-right: ACF with ±1.96/√n significance bounds.
    """
    r = residuals.dropna().to_numpy()
    n = len(r)
    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1)) if n > 1 else 1.0

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Residuals over time", "Histogram + Normal(μ, σ)",
            "Normal Q-Q plot", f"ACF (up to lag {lb_lags})",
        ),
        vertical_spacing=0.18, horizontal_spacing=0.12,
    )

    # (1,1) residuals vs index.
    fig.add_trace(
        go.Scatter(x=np.arange(n), y=r, mode="lines",
                   line=dict(color="#4B9CD3", width=1),
                   hovertemplate="t=%{x}: %{y:.3g}<extra></extra>",
                   showlegend=False),
        row=1, col=1,
    )
    fig.add_hline(y=0, line=dict(color="#888", width=1, dash="dot"), row=1, col=1)

    # (1,2) histogram + normal PDF overlay.
    fig.add_trace(
        go.Histogram(x=r, nbinsx=40, histnorm="probability density",
                     marker_color="#4B9CD3", opacity=0.7, showlegend=False,
                     hovertemplate="[%{x}]: %{y:.4f}<extra></extra>"),
        row=1, col=2,
    )
    if sigma > 0:
        xs = np.linspace(r.min(), r.max(), 200)
        ys = scipy_stats.norm.pdf(xs, mu, sigma)
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines",
                       line=dict(color="#E74C3C", width=2),
                       hovertemplate="Normal<extra></extra>", showlegend=False),
            row=1, col=2,
        )

    # (2,1) Q-Q plot.
    if n > 1 and sigma > 0:
        sorted_r = np.sort(r)
        quantiles = (np.arange(1, n + 1) - 0.5) / n
        theoretical = scipy_stats.norm.ppf(quantiles, loc=mu, scale=sigma)
        fig.add_trace(
            go.Scatter(x=theoretical, y=sorted_r, mode="markers",
                       marker=dict(color="#4B9CD3", size=4, opacity=0.7),
                       hovertemplate="theo=%{x:.2g}, obs=%{y:.2g}<extra></extra>",
                       showlegend=False),
            row=2, col=1,
        )
        # 45-degree reference line.
        lo = min(theoretical.min(), sorted_r.min())
        hi = max(theoretical.max(), sorted_r.max())
        fig.add_trace(
            go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                       line=dict(color="#E74C3C", width=1.5, dash="dash"),
                       hoverinfo="skip", showlegend=False),
            row=2, col=1,
        )

    # (2,2) ACF with significance band.
    if n > 3:
        max_lag = int(min(lb_lags, n - 1))
        acf_vals: list[float] = [1.0]
        r_centered = r - mu
        denom = float(np.sum(r_centered ** 2))
        for k in range(1, max_lag + 1):
            num = float(np.sum(r_centered[:-k] * r_centered[k:]))
            acf_vals.append(num / denom if denom > 0 else 0.0)
        lags = np.arange(0, max_lag + 1)
        bound = 1.96 / np.sqrt(n)
        fig.add_trace(
            go.Bar(x=lags, y=acf_vals, marker_color="#4B9CD3",
                   hovertemplate="lag %{x}: ACF=%{y:.3f}<extra></extra>",
                   showlegend=False),
            row=2, col=2,
        )
        fig.add_hline(y=bound, line=dict(color="#E74C3C", width=1, dash="dot"), row=2, col=2)
        fig.add_hline(y=-bound, line=dict(color="#E74C3C", width=1, dash="dot"), row=2, col=2)
        fig.add_hline(y=0, line=dict(color="#888", width=0.8), row=2, col=2)

    # Axis labels.
    fig.update_xaxes(title_text="Observation index", row=1, col=1)
    fig.update_yaxes(title_text="Residual", row=1, col=1)
    fig.update_xaxes(title_text="Residual", row=1, col=2)
    fig.update_yaxes(title_text="Density", row=1, col=2)
    fig.update_xaxes(title_text="Theoretical quantile", row=2, col=1)
    fig.update_yaxes(title_text="Observed quantile", row=2, col=1)
    fig.update_xaxes(title_text="Lag", row=2, col=2)
    fig.update_yaxes(title_text="Autocorrelation", row=2, col=2)

    fig.update_layout(
        height=620, margin=dict(t=50, l=50, r=20, b=40),
        bargap=0.05,
    )
    return fig


def _history_series(df_clean: pd.DataFrame) -> pd.Series:
    return pd.Series(
        df_clean["y"].to_numpy(),
        index=pd.DatetimeIndex(df_clean["date"]),
        name="Close",
    )


def _make_chart(history: pd.Series, fc: ForecastResult, history_days: int) -> go.Figure:
    recent = history.iloc[-history_days:]
    cutoff = fc.point.index[0]

    fig = go.Figure()

    # Shaded CI band — two-trace fill trick (upper on top, then lower with fill="tonexty").
    fig.add_trace(
        go.Scatter(
            x=fc.point.index, y=fc.upper, name=f"Upper {fc.ci_level:.0%}",
            line=dict(color="rgba(231, 76, 60, 0)"),
            showlegend=False, hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc.point.index, y=fc.lower, name=f"{fc.ci_level:.0%} CI",
            line=dict(color="rgba(231, 76, 60, 0)"),
            fill="tonexty", fillcolor="rgba(231, 76, 60, 0.18)",
            hovertemplate="%{x|%Y-%m-%d}: [%{y:$,.0f}, ...]<extra></extra>",
        )
    )

    # Historical close.
    fig.add_trace(
        go.Scatter(
            x=recent.index, y=recent.values, name="History",
            line=dict(color="#4B9CD3", width=1.6),
            hovertemplate="%{x|%Y-%m-%d}: $%{y:,.0f}<extra>Close</extra>",
        )
    )

    # Forecast point (dashed).
    fig.add_trace(
        go.Scatter(
            x=fc.point.index, y=fc.point.values, name=f"{fc.model_name} forecast",
            line=dict(color="#E74C3C", width=2.2, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}: $%{y:,.0f}<extra>Forecast</extra>",
        )
    )

    # Vertical marker at the forecast start.
    # NOTE: pass as ISO string, not pd.Timestamp — mixing Timestamp with
    # annotation_text triggers `sum([Timestamp])` inside plotly's
    # shapeannotation module which pandas refuses.
    cutoff_str = cutoff.strftime("%Y-%m-%d")
    fig.add_shape(
        type="line",
        xref="x", yref="paper",
        x0=cutoff_str, x1=cutoff_str,
        y0=0, y1=1,
        line=dict(color="#888", width=1.2, dash="dot"),
    )
    fig.add_annotation(
        x=cutoff_str, y=1.02,
        xref="x", yref="paper",
        text=f"Forecast start ({cutoff_str})",
        showarrow=False,
        font=dict(size=11, color="#888"),
        xanchor="left",
    )

    fig.update_layout(
        height=520,
        title=f"{fc.model_name} — {fc.horizon}-day forecast at {fc.ci_level:.0%} CI",
        xaxis_title="Date",
        yaxis_title="USD",
        hovermode="x unified",
        margin=dict(t=60, l=50, r=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render() -> None:
    st.subheader("Forecast")

    df = st.session_state.get("df_clean")
    last: ForecastResult | None = st.session_state.get("forecast_last")

    if df is None:
        st.info("Upload a CSV from the sidebar, then click **Generate Forecast** to see a forecast chart here.")
        return

    if last is None:
        st.info(
            "No forecast yet. Configure the sidebar (model, horizon, CI), then click "
            "**Generate Forecast**. The chart will render here."
        )
        return

    history = _history_series(df)

    # History window control — defaults to 180 days, but let the user zoom out.
    max_history = min(len(history), 5 * 365)
    default = min(HISTORY_WINDOW_DAYS, max_history)
    col_slider, col_spacer = st.columns([1, 2])
    with col_slider:
        history_days = st.slider(
            "History window (days)",
            min_value=30,
            max_value=max_history,
            value=default,
            step=30,
            help="How much past price to show alongside the forecast.",
        )

    st.plotly_chart(_make_chart(history, last, history_days), use_container_width=True)

    # Compact summary under the chart.
    s = last.summary()
    last_known = float(history.iloc[-1])
    delta_abs = s["point_last"] - last_known
    delta_pct = delta_abs / last_known
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last known close", f"${last_known:,.0f}", help=f"{history.index[-1].date()}")
    c2.metric(
        f"Forecast at day {s['horizon']}",
        f"${s['point_last']:,.0f}",
        f"{delta_pct:+.2%}",
        help=f"Versus last known close; date {s['end'].date()}",
    )
    c3.metric("Avg band width", f"{s['band_mean_pct']:.1%}", help="(upper − lower) / point")
    c4.metric("Model", s["model"])

    # Residual diagnostics — Box-Jenkins post-fit sanity checks.
    rd = last.artifacts.get("residual_diagnostics")
    if rd and rd.get("n", 0) > 0:
        lb_p = rd["ljung_box_pvalue"]
        jb_p = rd["jarque_bera_pvalue"]
        lb_ok = lb_p >= 0.05
        jb_ok = jb_p >= 0.05
        with st.expander("Residual diagnostics", expanded=False):
            st.markdown(
                "**Ljung-Box** tests whether residuals are white noise.\n\n"
                "**Jarque-Bera** tests whether residuals are Gaussian."
            )
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Residual mean", f"{rd['mean']:.3g}")
            d2.metric("Residual std", f"{rd['std']:.3g}")
            d3.metric("Skewness", f"{rd['skew']:+.2f}", help="0 for Gaussian")
            d4.metric(
                "Excess kurtosis",
                f"{rd['kurtosis']:+.2f}",
                help="0 for Gaussian; > 0 = fat tails, < 0 = thin tails",
            )
            diag_df = pd.DataFrame({
                "Test": ["Ljung-Box", "Jarque-Bera"],
                "Statistic": [rd["ljung_box_stat"], rd["jarque_bera_stat"]],
                "p-value": [lb_p, jb_p],
                "Pass (α=0.05)": [lb_ok, jb_ok],
                "Null hypothesis": [
                    f"residuals are white noise up to lag {rd['ljung_box_lags']}",
                    "residuals are normally distributed",
                ],
            })
            st.dataframe(diag_df, use_container_width=True, hide_index=True)

            residuals = last.artifacts.get("residual_series")
            if residuals is not None and len(residuals) > 3:
                st.plotly_chart(
                    _residual_analysis_chart(residuals, lb_lags=rd["ljung_box_lags"] * 3),
                    use_container_width=True,
                )

