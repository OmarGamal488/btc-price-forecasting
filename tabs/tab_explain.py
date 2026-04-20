"""Explainability tab — per-model interpretability surfaces.

Reads the most recent ForecastResult from ``st.session_state["forecast_last"]``
and renders:

- **ARIMA**: fitted AR/MA coefficient bar chart + AIC/BIC/LLF card.
- **Prophet**: decomposition components (trend / yearly / weekly / extra
  regressors) from ``artifacts["components"]``.
- **ElasticNet+XGBoost**: ElasticNet coefficients (signed, scaled features),
  XGBoost gain-based feature importances, and a SHAP summary plot if ``shap``
  is available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.base import ForecastResult


# -----------------------------------------------------------------------------
# ARIMA panel
# -----------------------------------------------------------------------------
def _render_arima(last: ForecastResult) -> None:
    order = last.artifacts.get("order", (1, 1, 1))
    p, d, q = order
    st.markdown(f"**ARIMA({p}, {d}, {q})** — information criteria")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AIC", f"{last.artifacts.get('aic', float('nan')):.1f}",
              help="Akaike Information Criterion — lower is better.")
    c2.metric("BIC", f"{last.artifacts.get('bic', float('nan')):.1f}",
              help="Bayesian Information Criterion — penalises parameters harder than AIC.")
    c3.metric("Log-likelihood", f"{last.artifacts.get('llf', float('nan')):.1f}")
    c4.metric("Error model",
              "multiplicative" if last.artifacts.get("log_transform") else "additive",
              help="log-space fit if multiplicative; raw-space if additive.")

    st.caption(
        f"Order `(p, d, q) = ({p}, {d}, {q})` was chosen by EDA — ADF → d=1, "
        "PACF → p=1, ACF of differenced series → q=1."
    )


# -----------------------------------------------------------------------------
# Prophet panel
# -----------------------------------------------------------------------------
def _render_prophet(last: ForecastResult) -> None:
    components: pd.DataFrame | None = last.artifacts.get("components")
    if components is None or components.empty:
        st.info("No components in this fit.")
        return

    st.markdown("**Prophet decomposition** — how the additive model explains the forecast.")
    regressors = last.artifacts.get("regressors", [])
    ncomp = st.columns(3)
    ncomp[0].metric("Changepoints used", last.artifacts.get("n_changepoints", "–"))
    ncomp[1].metric("Regressors",
                    ", ".join(regressors) if regressors else "none",
                    help="External regressors added to the model (see models/prophet_model.py).")
    ncomp[2].metric("Seasonalities (weekly/yearly)",
                    f"{last.hyperparams.get('weekly_seasonality')}/"
                    f"{last.hyperparams.get('yearly_seasonality')}")

    component_cols = [c for c in components.columns if c != "date"]
    if not component_cols:
        st.info("No component columns in artifacts.")
        return

    # Plot each component as its own small line chart.
    for col in component_cols:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=components.index, y=components[col],
            mode="lines", line=dict(color="#4B9CD3", width=1.4),
            name=col,
            hovertemplate=f"%{{x|%Y-%m-%d}}: {col} = %{{y:.2f}}<extra></extra>",
        ))
        fig.update_layout(
            height=220,
            title=f"Component: {col}",
            margin=dict(t=40, l=50, r=20, b=30),
            showlegend=False,
        )
        fig.add_hline(y=0, line=dict(color="#888", width=0.8, dash="dot"))
        st.plotly_chart(fig, use_container_width=True)


# -----------------------------------------------------------------------------
# ElasticNet+XGBoost panel
# -----------------------------------------------------------------------------
def _enet_bar(coeffs: dict[str, float]) -> go.Figure:
    """Signed ElasticNet coefficients (in scaled-feature space)."""
    items = sorted(coeffs.items(), key=lambda kv: abs(kv[1]), reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#4B9CD3" if v >= 0 else "#E74C3C" for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=colors,
        hovertemplate="%{y}: β=%{x:+.3f}<extra></extra>",
    ))
    fig.update_layout(
        height=420,
        title="ElasticNet coefficients (scaled features)",
        xaxis_title="Coefficient (β)",
        yaxis=dict(autorange="reversed"),
        margin=dict(t=40, l=120, r=20, b=40),
    )
    fig.add_vline(x=0, line=dict(color="#888", width=0.8))
    return fig


def _xgb_importance_bar(importances: dict[str, float]) -> go.Figure:
    items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color="#4B9CD3",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        height=420,
        title="XGBoost gain-based feature importance (residual model)",
        xaxis_title="Relative importance",
        yaxis=dict(autorange="reversed"),
        margin=dict(t=40, l=120, r=20, b=40),
    )
    return fig


def _render_hybrid(last: ForecastResult) -> None:
    artifacts = last.artifacts
    hparams = last.hyperparams

    st.markdown("**ElasticNet + XGBoost hybrid** — two stages, two explanations.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Base L1 ratio", f"{hparams.get('base_l1_ratio', float('nan')):.2f}",
              help="1.0 = pure Lasso, 0.0 = pure Ridge. CV-selected.")
    c2.metric("Base α", f"{hparams.get('base_alpha', float('nan')):.3g}",
              help="Regularisation strength selected by ElasticNetCV.")
    c3.metric("Train rows", f"{hparams.get('n_train', 0):,}")
    c4.metric("Residual σ", f"${artifacts.get('residual_std', 0):,.0f}",
              help="Standard deviation of training residuals.")

    st.markdown("##### Stage 1 — ElasticNet (trend extractor)")
    base_coeffs = artifacts.get("base_coefficients")
    if base_coeffs:
        st.plotly_chart(_enet_bar(base_coeffs), use_container_width=True)
    else:
        st.info("No ElasticNet coefficients in artifacts.")

    st.markdown("##### Stage 2 — XGBoost on residuals")
    importances = artifacts.get("feature_importances")
    if importances:
        st.plotly_chart(_xgb_importance_bar(importances), use_container_width=True)


# -----------------------------------------------------------------------------
# Top-level render
# -----------------------------------------------------------------------------
def render() -> None:
    st.subheader("Explainability — how each model reaches its forecast")

    last: ForecastResult | None = st.session_state.get("forecast_last")
    if last is None:
        st.info(
            "Generate a forecast from the sidebar first. Different models expose "
            "different explanations: ARIMA shows its coefficients, Prophet shows its "
            "decomposition components, and ElasticNet+XGBoost shows both the linear "
            "coefficients and the tree-based residual importances."
        )
        return

    st.caption(
        f"Current forecast: **{last.model_name}**, horizon "
        f"{last.horizon} days, CI {last.ci_level:.0%}."
    )
    st.divider()

    if last.model_name == "ARIMA":
        _render_arima(last)
    elif last.model_name == "Prophet":
        _render_prophet(last)
    elif "XGBoost" in last.model_name:
        _render_hybrid(last)
    elif last.model_name == "LSTM":
        _render_lstm(last)
    elif last.model_name == "Chronos":
        _render_chronos(last)
    else:
        st.info(f"No explainability panel for {last.model_name!r} yet.")


def _render_chronos(last: ForecastResult) -> None:
    hparams = last.hyperparams
    artifacts = last.artifacts

    st.markdown(
        "**Chronos** — a pretrained T5-style transformer for time series. "
        "**Zero-shot**: it has never seen Bitcoin. There are no trained "
        "weights specific to this data."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", hparams.get("chronos_model", "–").split("/")[-1])
    c2.metric("Variant",
              hparams.get("variant", "?").upper(),
              help="BOLT = direct quantile regression (fast, 2024); "
                   "T5 = autoregressive sampling (original).")
    c3.metric("Context used",
              f"{hparams.get('context_length_used', 0):,}",
              help="Most recent closes fed to the transformer. Capped at 512 tokens.")
    c4.metric("Truncated?",
              "Yes" if hparams.get("context_truncated") else "No",
              help="If history exceeds 512 days, only the last 512 are used.")

    if hparams.get("clipped_to_training_grid"):
        st.warning(
            "⚠️ **CI clipped**: Chronos-Bolt was trained on quantiles "
            "q0.1–q0.9. The requested CI level exceeds that range, so the "
            "displayed interval is actually the 80% band (q0.1 / q0.9). "
            "To get an exact band, request ≤ 80% CI. Original Chronos "
            "(T5) supports any quantile via sampling."
        )

    # Quantile-fan visualisation — shows how uncertainty evolves with horizon.
    q_matrix = artifacts.get("quantile_matrix")
    if q_matrix is not None and getattr(q_matrix, "size", 0) > 0:
        horizon_len = q_matrix.shape[0]
        x = np.arange(1, horizon_len + 1)
        q_lo = q_matrix[:, 0]
        q_med = q_matrix[:, 1]
        q_hi = q_matrix[:, 2]
        ci_pct = int(round((1 - 2 * hparams.get("quantile_levels", [0.025])[0]) * 100))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=q_hi, mode="lines",
            line=dict(color="rgba(231, 76, 60, 0)"), showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=q_lo, mode="lines", name=f"{ci_pct}% CI",
            line=dict(color="rgba(231, 76, 60, 0)"),
            fill="tonexty", fillcolor="rgba(231, 76, 60, 0.20)",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=q_med, mode="lines", name="Median",
            line=dict(color="#E74C3C", width=2, dash="dash"),
            hovertemplate="Day %{x}: $%{y:,.0f}<extra></extra>",
        ))
        fig.update_layout(
            height=360,
            title=f"Chronos quantile forecast ({ci_pct}% CI + median)",
            xaxis_title="Horizon day",
            yaxis_title="USD",
            margin=dict(t=50, l=50, r=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)



def _render_lstm(last: ForecastResult) -> None:
    hparams = last.hyperparams
    artifacts = last.artifacts

    st.markdown("**LSTM** — deep-learning sequence model with Monte Carlo dropout uncertainty.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hidden / layers",
              f"{hparams.get('hidden_size')} / {hparams.get('num_layers')}")
    c2.metric("Seq. length",
              f"{hparams.get('seq_len')} days",
              help="Size of the input window — how much past the LSTM sees per prediction.")
    c3.metric("Epochs run",
              f"{hparams.get('epochs_run')} / {hparams.get('epochs_max')}",
              help="Stopped early if training loss stagnated.")
    c4.metric("MC samples",
              f"{hparams.get('n_mc_samples')}",
              help="Forward passes with dropout ON used to build the CI.")

    losses = artifacts.get("loss_curve", [])
    if losses:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(1, len(losses) + 1)), y=losses,
            mode="lines+markers",
            line=dict(color="#4B9CD3", width=1.5),
            marker=dict(size=4),
            hovertemplate="Epoch %{x}: loss=%{y:.5f}<extra></extra>",
            showlegend=False,
        ))
        fig.update_layout(
            height=300,
            title="Training loss (MSE on scaled log-close)",
            xaxis_title="Epoch",
            yaxis_title="MSE",
            margin=dict(t=40, l=50, r=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
