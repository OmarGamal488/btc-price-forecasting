"""Bitcoin Price Forecasting Portal — Streamlit entry point.

Current state: Phases 1–5 done.
  - CSV upload + cleaning (auto-resample sub-daily to daily).
  - EDA tab: decomposition, ADF, ACF/PACF, returns histogram, rolling vol.
  - Feature Engineering tab: 16 features, correlation heatmap, explorers.
  - Sidebar config: model / horizon / CI / SMA/EMA overlays.
  - "Generate Forecast" button flips a session flag; forecasting runs from Phase 6.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from models import arima_model, chronos_model, lstm_model, prophet_model, xgboost_model
from models.base import ForecastResult
from src.config import ForecastConfig
from src.data_cleaning import CleaningReport, ValidationError, clean
from src.data_ingestion import IngestionError, load_csv
from tabs import tab_backtest as tab_backtest_mod
from tabs import tab_eda, tab_features
from tabs import tab_explain as tab_explain_mod
from tabs import tab_forecast as tab_forecast_mod

MODELS_IMPLEMENTED = {"ARIMA", "Prophet", "ElasticNet+XGBoost", "LSTM", "Chronos"}

st.set_page_config(
    page_title="Bitcoin Price Forecasting Portal",
    page_icon="₿",
    layout="wide",
)

st.title("Bitcoin Price Forecasting Portal")
st.caption(
    "ITI — Advanced AI Program • Time-Series Analysis & Forecasting  \n"
    "**Omar Gamal** • Track AI • Intake 46"
)


def _ingest_and_clean(uploaded, price_col: str, gap_strategy: str) -> None:
    """Read the uploaded file, clean it, cache result in session_state."""
    try:
        raw = load_csv(uploaded)
    except IngestionError as exc:
        st.session_state["clean_error"] = f"Ingestion failed: {exc}"
        st.session_state.pop("df_clean", None)
        st.session_state.pop("clean_report", None)
        return

    # Capture ingestion metadata (exchange, schema variant, fast-path flag)
    # before clean() — pandas operations drop ``.attrs`` by default.
    ingest_meta = {
        "exchange": raw.attrs.get("exchange"),
        "schema_variant": raw.attrs.get("schema_variant"),
        "fast_path": raw.attrs.get("fast_path", False),
        "source_name": raw.attrs.get("source_name"),
    }

    try:
        df_clean, report = clean(raw, price_col=price_col, gap_strategy=gap_strategy)
    except ValidationError as exc:
        st.session_state["clean_error"] = f"Validation failed: {exc}"
        st.session_state.pop("df_clean", None)
        st.session_state.pop("clean_report", None)
        return

    st.session_state["df_clean"] = df_clean
    st.session_state["clean_report"] = report
    st.session_state["ingest_meta"] = ingest_meta
    st.session_state.pop("clean_error", None)


def _run_forecast(cfg: ForecastConfig, df_clean) -> ForecastResult | None:
    """Dispatch to the selected model; return None with an st.error on failure."""
    if cfg.model not in MODELS_IMPLEMENTED:
        st.warning(
            f"{cfg.model} isn't implemented yet. All five engines (ARIMA, Prophet, "
            "ElasticNet+XGBoost, LSTM, Chronos) are ready."
        )
        return None

    y_series = pd.Series(
        df_clean["y"].to_numpy(),
        index=pd.DatetimeIndex(df_clean["date"]),
        name="y",
    ).asfreq("D").ffill()

    try:
        if cfg.model == "ARIMA":
            with st.spinner("Fitting ARIMA…"):
                return arima_model.fit_and_forecast(y_series, horizon=cfg.horizon, ci_level=cfg.ci_level)
        if cfg.model == "Prophet":
            with st.spinner("Fitting Prophet (may take ~10s on 5000+ rows)…"):
                return prophet_model.fit_and_forecast(
                    y_series,
                    horizon=cfg.horizon,
                    ci_level=cfg.ci_level,
                    weekly_seasonality=cfg.prophet_weekly_seasonality,
                    yearly_seasonality=cfg.prophet_yearly_seasonality,
                    use_halving_regressor=cfg.prophet_use_halving_regressor,
                )
        if cfg.model == "ElasticNet+XGBoost":
            with st.spinner("Fitting ElasticNet base + XGBoost residual (point + 2 quantile models)…"):
                return xgboost_model.fit_and_forecast(df_clean, horizon=cfg.horizon, ci_level=cfg.ci_level)
        if cfg.model == "LSTM":
            with st.spinner("Training LSTM (may take ~30s on 5000+ rows)…"):
                return lstm_model.fit_and_forecast(df_clean, horizon=cfg.horizon, ci_level=cfg.ci_level)
        if cfg.model == "Chronos":
            with st.spinner(
                "Running Chronos zero-shot forecast (first call downloads ~400 MB)…"
            ):
                return chronos_model.fit_and_forecast(df_clean, horizon=cfg.horizon, ci_level=cfg.ci_level)
    except Exception as exc:  # surface to the user rather than crashing the whole app
        st.error(f"{cfg.model} fit failed: {exc}")
        return None
    return None


# =============================================================================
# SIDEBAR (Phase 5 — Configuration)
# =============================================================================
with st.sidebar:
    st.header("Configuration")

    # --- Data ---
    uploaded = st.file_uploader("Upload Kaggle BTC CSV", type=["csv"], key="csv_upload")
    price_col = st.selectbox(
        "Price column (target)",
        ["Close", "Open", "High", "Low"],
        key="price_col",
        help="Which OHLC column the models will forecast.",
    )
    # Gap strategy is hardcoded to "fill" for BTC. The market is 24/7 so no
    # genuine gaps exist; ffill is the only choice that keeps ARIMA / XGBoost
    # / LSTM / Chronos semantically correct, and Prophet tolerates it.
    # Exposed in the library API (data_cleaning.clean) but hidden from the UI.
    gap_strategy = "fill"

    if uploaded is not None:
        _ingest_and_clean(uploaded, price_col, gap_strategy)

    st.divider()

    # --- Forecast parameters ---
    st.subheader("Forecasting")
    st.selectbox(
        "Model",
        ["Prophet", "ARIMA", "ElasticNet+XGBoost", "LSTM", "Chronos"],
        key="model",
        help="Five engines, one paradigm each: statistical (ARIMA), probabilistic (Prophet), "
        "ML (ElasticNet base + XGBoost residual), DL (LSTM), foundation (Chronos).",
    )
    st.slider("Forecast horizon (days)", 7, 90, 30, key="horizon")
    st.radio(
        "Confidence interval",
        ["80%", "95%"],
        horizontal=True,
        key="ci",
        help="Width of the uncertainty band around the point forecast.",
    )

    # --- Prophet-specific options ---
    if st.session_state.get("model") == "Prophet":
        with st.expander("Prophet options", expanded=False):
            st.checkbox(
                "Weekly seasonality",
                value=False,
                key="prophet_weekly",
                help=(
                    "Default OFF for BTC. The Monday effect in BTC returns "
                    "does not persist post-2015 (Liu & Serletis, 2024). "
                    "Turn ON to inspect the weekly component anyway."
                ),
            )
            st.checkbox(
                "Yearly seasonality",
                value=False,
                key="prophet_yearly",
                help=(
                    "Default OFF for BTC. Month-of-year is not a statistically "
                    "dependable predictor of BTC returns (Coinbase Research, "
                    "Sep 2025). Turn ON to see the yearly Fourier component."
                ),
            )
            st.checkbox(
                "Halving regressor (days_since_halving)",
                value=True,
                key="prophet_halving",
                help=(
                    "Default ON. The 4-year halving cycle is BTC's most durable "
                    "macro driver and is deterministic (known for any future "
                    "date). Turn OFF for ablation."
                ),
            )

    st.divider()

    # --- Chart overlays (§7 step 17) ---
    with st.expander("Chart overlays", expanded=False):
        sma_raw = st.text_input(
            "SMA periods (days)",
            value="20, 50",
            key="sma_periods_raw",
            help="Comma-separated list of SMA window sizes (positive integers). "
                 "Example: 5, 20, 50, 200. Display-only — the ElasticNet+XGBoost "
                 "sma_20 feature remains leakage-safe (shifted by 1).",
        )
        ema_raw = st.text_input(
            "EMA spans",
            value="12, 26",
            key="ema_spans_raw",
            help="Comma-separated list of EMA spans (positive integers). "
                 "Example: 12, 26, 50. Spans 12 + 26 form the classic MACD base.",
        )
        apply_overlays = st.button(
            "Apply overlays",
            key="apply_overlays_btn",
            use_container_width=True,
            help="Parse and apply the SMA/EMA values above to every chart.",
        )

        def _parse_periods(s: str, label: str) -> tuple[int, ...]:
            parsed: list[int] = []
            for tok in (s or "").replace(";", ",").split(","):
                tok = tok.strip()
                if not tok:
                    continue
                try:
                    v = int(tok)
                    if v > 0 and v not in parsed:
                        parsed.append(v)
                    else:
                        st.caption(f"⚠️ Ignored invalid {label} value: `{tok}` (must be a positive integer).")
                except ValueError:
                    st.caption(f"⚠️ Ignored invalid {label} value: `{tok}` (not an integer).")
            return tuple(parsed)

        # Seed session state with the defaults on first load so charts render
        # overlays before the user clicks Apply. Subsequent clicks re-parse.
        if "sma_periods" not in st.session_state:
            st.session_state["sma_periods"] = (20, 50)
        if "ema_spans" not in st.session_state:
            st.session_state["ema_spans"] = (12, 26)
        if apply_overlays:
            st.session_state["sma_periods"] = _parse_periods(sma_raw, "SMA")
            st.session_state["ema_spans"] = _parse_periods(ema_raw, "EMA")
            st.success(
                f"Applied: SMA={list(st.session_state['sma_periods'])}, "
                f"EMA={list(st.session_state['ema_spans'])}"
            )

    st.divider()

    # --- Action ---
    has_clean = "df_clean" in st.session_state
    clicked = st.button(
        "Generate Forecast",
        type="primary",
        disabled=not has_clean,
        help="Upload data first" if not has_clean else "Runs the selected model with current config.",
        use_container_width=True,
    )
    if clicked:
        st.session_state["forecast_config"] = ForecastConfig.from_session_state(dict(st.session_state))
        st.session_state["run_forecast"] = True


# =============================================================================
# TOP STATUS PANEL
# =============================================================================
if err := st.session_state.get("clean_error"):
    st.error(err)
elif (report := st.session_state.get("clean_report")) is not None:
    assert isinstance(report, CleaningReport)
    span_days = (report.date_max - report.date_min).days + 1
    if report.resampled_to_daily:
        st.info(
            f"📉 Detected **{report.original_granularity}** granularity; auto-resampled to daily OHLCV "
            f"({report.rows_in:,} → {report.rows_out:,} rows)."
        )
    cols = st.columns(5)
    cols[0].metric(
        "Rows (daily)",
        f"{report.rows_out:,}",
        f"{report.rows_out - report.rows_in:+,}",
        help=f"Input granularity: {report.original_granularity}",
    )
    cols[1].metric("Start date", f"{report.date_min.date()}")
    cols[2].metric("End date", f"{report.date_max.date()}", help=f"Span: {span_days:,} days")
    cols[3].metric("Gaps", report.gaps_detected, help=f"Strategy: {report.gap_strategy}")
    cols[4].metric("Duplicates dropped", report.duplicates_dropped)

    if st.session_state.pop("run_forecast", False):
        cfg = st.session_state.get("forecast_config")
        assert isinstance(cfg, ForecastConfig)
        result = _run_forecast(cfg, st.session_state["df_clean"])
        if result is not None:
            st.session_state.setdefault("forecast_results", {})
            st.session_state["forecast_results"][cfg.model] = result
            st.session_state["forecast_last"] = result

    # Summary card for the most recent successful forecast.
    if (last := st.session_state.get("forecast_last")) is not None:
        s = last.summary()
        st.success(
            f"✅ **{s['model']}** forecast ready — horizon **{s['horizon']}d** "
            f"(**{s['ci_level']:.0%}** CI, {s['start'].date()} → {s['end'].date()})."
        )
        fc_cols = st.columns(4)
        fc_cols[0].metric("First day point", f"${s['point_first']:,.0f}")
        fc_cols[1].metric("Last day point", f"${s['point_last']:,.0f}")
        fc_cols[2].metric("Avg band width", f"{s['band_mean_pct']:.1%}", help="(upper − lower) / point, averaged across horizon")
        extra = last.artifacts
        if last.model_name == "ARIMA":
            fc_cols[3].metric("AIC", f"{extra.get('aic', float('nan')):.1f}", help=f"order={extra.get('order')}")
        elif last.model_name == "Prophet":
            fc_cols[3].metric("Changepoints", extra.get("n_changepoints", "–"))
        elif last.model_name == "ElasticNet+XGBoost":
            top_base = extra.get("top_5_base_features", [])
            if top_base:
                name, coef = top_base[0]
                fc_cols[3].metric(
                    "Top base feature",
                    name,
                    f"β={coef:+.2f}",
                    help=(
                        f"Largest |coefficient| in the ElasticNet stage "
                        f"(scaled features). l1_ratio="
                        f"{last.hyperparams.get('base_l1_ratio', float('nan')):.2f}, "
                        f"α={last.hyperparams.get('base_alpha', float('nan')):.3g}."
                    ),
                )
        fc_frame = last.to_frame()
        with st.expander(f"Forecast table — all {len(fc_frame)} days", expanded=False):
            st.dataframe(fc_frame, use_container_width=True)
            st.download_button(
                "Download forecast as CSV",
                fc_frame.to_csv().encode("utf-8"),
                file_name=f"forecast_{last.model_name.lower()}_{last.horizon}d.csv",
                mime="text/csv",
            )

else:
    st.info("Upload a Kaggle BTC CSV from the sidebar to begin.")


# =============================================================================
# TABS
# =============================================================================
tab_eda_ph, tab_features_ph, tab_forecast_ph, tab_backtest_ph, tab_explain = st.tabs(
    [
        "EDA & Stats",
        "Feature Engineering",
        "Forecast",
        "Backtesting",
        "Explainability",
    ]
)

with tab_eda_ph:
    tab_eda.render()

with tab_features_ph:
    tab_features.render()

with tab_forecast_ph:
    tab_forecast_mod.render()

with tab_backtest_ph:
    tab_backtest_mod.render()

with tab_explain:
    tab_explain_mod.render()
