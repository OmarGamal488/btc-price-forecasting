"""Backtesting tab — assignment section C ("MAE/RMSE in USD").

Renders a train/test split, point-forecast scoring for the currently
selected model, and caches results per-model in session state so the
user can compare across runs.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtesting import (
    BacktestError,
    BacktestResult,
    WalkForwardResult,
    backtest,
    backtest_one_step,
    walk_forward_backtest,
)


def _chart(result: BacktestResult) -> go.Figure:
    """Actual vs predicted over the test window, with CI band."""
    fig = go.Figure()

    # CI band (invisible upper → filled lower).
    fig.add_trace(go.Scatter(
        x=result.upper.index, y=result.upper.values,
        name=f"Upper {result.ci_level:.0%}",
        line=dict(color="rgba(231, 76, 60, 0)"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=result.lower.index, y=result.lower.values,
        name=f"{result.ci_level:.0%} CI",
        line=dict(color="rgba(231, 76, 60, 0)"),
        fill="tonexty", fillcolor="rgba(231, 76, 60, 0.18)",
        hovertemplate="%{x|%Y-%m-%d}: [%{y:$,.0f}, …]<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=result.actual.index, y=result.actual.values,
        name="Actual", mode="lines+markers",
        line=dict(color="#4B9CD3", width=2),
        marker=dict(size=5),
        hovertemplate="%{x|%Y-%m-%d}: $%{y:,.0f}<extra>Actual</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=result.predicted.index, y=result.predicted.values,
        name="Predicted", mode="lines+markers",
        line=dict(color="#E74C3C", width=2, dash="dash"),
        marker=dict(size=5),
        hovertemplate="%{x|%Y-%m-%d}: $%{y:,.0f}<extra>Predicted</extra>",
    ))
    fig.update_layout(
        height=460,
        title=(
            f"{result.model_name} — {result.test_days}-day backtest "
            f"(MAE ${result.mae:,.0f} • RMSE ${result.rmse:,.0f} • MAPE {result.mape:.2f}%)"
        ),
        xaxis_title="Date",
        yaxis_title="USD",
        hovermode="x unified",
        margin=dict(t=60, l=50, r=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _metric_cards(result: BacktestResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "MAE (USD)",
        f"${result.mae:,.0f}",
        help="Mean Absolute Error — average USD miss on the held-out window.",
    )
    c2.metric(
        "RMSE (USD)",
        f"${result.rmse:,.0f}",
        help="Root Mean Squared Error — penalises large misses more than MAE.",
    )
    c3.metric(
        "MAPE (%)",
        f"{result.mape:.2f}%",
        help="Mean Absolute Percentage Error — scale-invariant benchmark.",
    )
    c4.metric(
        f"CI coverage ({result.ci_level:.0%})",
        f"{result.ci_coverage:.0%}",
        f"{(result.ci_coverage - result.ci_level) * 100:+.1f} pp",
        help=(
            "Fraction of actual values that fell inside the predicted interval. "
            f"Target: ≈ {result.ci_level:.0%}. Delta shows over- or under-coverage."
        ),
    )


def _wf_metric_cards(wf: WalkForwardResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "MAE mean ± std (USD)",
        f"${wf.mae_mean:,.0f}",
        f"± ${wf.mae_std:,.0f}",
        help="Mean across folds ± one standard deviation. Stable models have small std.",
    )
    c2.metric(
        "RMSE mean ± std (USD)",
        f"${wf.rmse_mean:,.0f}",
        f"± ${wf.rmse_std:,.0f}",
        help="Mean across folds ± one standard deviation.",
    )
    c3.metric(
        "MAPE mean ± std (%)",
        f"{wf.mape_mean:.2f}%",
        f"± {wf.mape_std:.2f}",
    )
    c4.metric(
        "Folds",
        f"{wf.n_folds}",
        f"{wf.test_days} days each",
    )


def _wf_per_fold_chart(wf: WalkForwardResult) -> go.Figure:
    """MAE and RMSE across folds — error bars show within-fold point metric."""
    fold_ids = list(range(1, wf.n_folds + 1))
    mae_vals = [f.mae for f in wf.folds]
    rmse_vals = [f.rmse for f in wf.folds]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=fold_ids, y=mae_vals, name="MAE",
        marker_color="#4B9CD3",
        hovertemplate="Fold %{x}: MAE $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=fold_ids, y=rmse_vals, name="RMSE",
        marker_color="#E74C3C",
        hovertemplate="Fold %{x}: RMSE $%{y:,.0f}<extra></extra>",
    ))
    fig.add_hline(
        y=wf.mae_mean, line=dict(color="#4B9CD3", dash="dot"),
        annotation_text=f"MAE mean ${wf.mae_mean:,.0f}",
        annotation_position="top left",
    )
    fig.add_hline(
        y=wf.rmse_mean, line=dict(color="#E74C3C", dash="dot"),
        annotation_text=f"RMSE mean ${wf.rmse_mean:,.0f}",
        annotation_position="bottom right",
    )
    fig.update_layout(
        height=360,
        title=f"{wf.model_name} — per-fold errors across {wf.n_folds} expanding-window folds",
        xaxis_title="Fold (earliest → latest)",
        yaxis_title="USD",
        barmode="group",
        margin=dict(t=50, l=50, r=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _leaderboard(results: dict[str, BacktestResult]) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        rows.append({
            "Model": name,
            "MAE (USD)": round(r.mae, 0),
            "RMSE (USD)": round(r.rmse, 0),
            "MAPE (%)": round(r.mape, 2),
            f"CI coverage ({r.ci_level:.0%})": f"{r.ci_coverage:.0%}",
            "Test window": f"{r.test_start.date()} → {r.test_end.date()}",
        })
    df = pd.DataFrame(rows).sort_values("MAE (USD)")
    return df


def render() -> None:
    st.subheader("Backtesting — train/test split in USD")

    df = st.session_state.get("df_clean")
    if df is None:
        st.info("Upload a CSV from the sidebar first.")
        return

    cfg = st.session_state.get("forecast_config")
    selected_model = st.session_state.get("model", "Prophet")

    mode = st.radio(
        "Backtest mode",
        ["Single split", "Walk-forward (multi-fold)"],
        horizontal=True,
        key="backtest_mode",
        help=(
            "**Single split** — one holdout window at the end. Fast, one number.\n\n"
            "**Walk-forward** — N contiguous holdout windows; reports mean ± std "
            "across folds so you can see how stable the model is across regimes."
        ),
    )

    if mode == "Single split":
        col_days, col_ci, col_run = st.columns([2, 1, 1])
    else:
        col_days, col_folds, col_ci, col_run = st.columns([2, 1, 1, 1])

    with col_days:
        test_days = st.slider(
            "Test-window length (days)",
            min_value=7, max_value=730,
            value=cfg.horizon if cfg else 30, step=1,
            key="backtest_days",
            help="For walk-forward, this is the size of each fold's test window.",
        )
    if mode == "Walk-forward (multi-fold)":
        with col_folds:
            n_folds = st.slider("Folds", min_value=2, max_value=10, value=5, key="backtest_folds")
    else:
        n_folds = 1
    with col_ci:
        ci_str = st.radio("CI", ["80%", "95%"], horizontal=True, key="backtest_ci", index=1)
        ci_level = 0.80 if ci_str == "80%" else 0.95
    with col_run:
        st.write("")
        st.write("")
        clicked = st.button(f"Run — {selected_model}", type="primary", use_container_width=True)

    # One-step toggle — only meaningful for the ML hybrid.
    one_step_mode = False
    if selected_model == "ElasticNet+XGBoost":
        one_step_mode = st.checkbox(
            "One-step-ahead mode",
            value=False,
            key="backtest_one_step",
            help=(
                "OFF (default): iterative multi-step forecast — predicts day 1, "
                "feeds that into day 2's features, etc. Matches the Forecast tab.\n\n"
                "ON: each test day is predicted independently using real "
                "historical features. No compounding."
            ),
        )

    results: dict[str, BacktestResult] = st.session_state.setdefault("backtest_results", {})

    if clicked:
        try:
            if mode == "Walk-forward (multi-fold)":
                with st.spinner(
                    f"Walk-forward: {selected_model} across {n_folds} folds of {test_days} days each…"
                ):
                    wf = walk_forward_backtest(
                        df, model_name=selected_model,
                        n_folds=n_folds, test_days=test_days,
                        ci_level=ci_level, one_step=one_step_mode,
                    )
                st.session_state["backtest_wf"] = wf
                st.session_state["backtest_last"] = wf.folds[-1]  # most recent fold for single-result rendering
            elif one_step_mode and selected_model == "ElasticNet+XGBoost":
                with st.spinner(f"One-step backtest on last {test_days} days…"):
                    result = backtest_one_step(df, test_days=test_days, ci_level=ci_level)
                results[result.model_name] = result
                st.session_state["backtest_last"] = result
                st.session_state.pop("backtest_wf", None)
            else:
                with st.spinner(f"Backtesting {selected_model} on last {test_days} days…"):
                    result = backtest(df, model_name=selected_model,
                                      test_days=test_days, ci_level=ci_level)
                results[selected_model] = result
                st.session_state["backtest_last"] = result
                st.session_state.pop("backtest_wf", None)
        except BacktestError as exc:
            st.error(f"Backtest failed: {exc}")
        except Exception as exc:  # noqa: BLE001 — surface model failures
            st.error(f"{selected_model} backtest failed: {exc}")

    # Walk-forward display takes over if a WF result is cached.
    wf = st.session_state.get("backtest_wf")
    if wf is not None:
        _wf_metric_cards(wf)
        st.caption(
            f"**{wf.model_name}** evaluated across {wf.n_folds} expanding-window folds "
            f"of {wf.test_days} days each "
            f"({wf.folds[0].test_start.date()} → {wf.folds[-1].test_end.date()})."
        )
        st.plotly_chart(_wf_per_fold_chart(wf), use_container_width=True)
        with st.expander(f"Per-fold detail — {wf.n_folds} folds", expanded=False):
            st.dataframe(wf.to_frame(), use_container_width=True, hide_index=True)
        st.divider()
        st.markdown("##### Most recent fold — chart & residuals")

    last = st.session_state.get("backtest_last")
    if last is None:
        st.info("Configure test-window size + CI, then click **Run backtest** above.")
        return

    _metric_cards(last)
    st.caption(
        f"**{last.model_name}** trained on {last.train_start.date()} → "
        f"{last.train_end.date()} ({(last.train_end - last.train_start).days + 1:,} days), "
        f"scored on {last.test_start.date()} → {last.test_end.date()}."
    )
    st.plotly_chart(_chart(last), use_container_width=True)

    # Per-day residuals table + CSV download.
    with st.expander(f"Per-day residuals — {last.test_days} rows", expanded=False):
        resid_df = last.to_frame().assign(
            **{"actual ($)": last.actual.round(0)}
        )[["actual ($)", "predicted", "lower", "upper", "error", "abs_error", "pct_error"]]
        st.dataframe(resid_df, use_container_width=True)
        st.download_button(
            "Download backtest residuals CSV",
            last.to_frame().to_csv().encode("utf-8"),
            file_name=f"backtest_{last.model_name.lower().replace('+', '_')}_{last.test_days}d.csv",
            mime="text/csv",
        )

    # Leaderboard — appears when the user has backtested more than one model.
    if len(results) > 1:
        st.markdown("#### Leaderboard (ranked by MAE)")
        st.dataframe(_leaderboard(results), use_container_width=True, hide_index=True)
