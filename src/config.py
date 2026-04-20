"""Typed configuration container — sidebar values → model kwargs.

The Streamlit sidebar stashes raw widget values in ``st.session_state`` under
fixed keys (``model``, ``horizon``, ``ci``, ``price_col``, ``gap_strategy``,
``sma_periods``, ``ema_spans``). Model modules must not read from session
state directly; they accept a ``ForecastConfig`` that converts and validates
those values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ModelName = str  # "Prophet" | "ARIMA" | "ElasticNet+XGBoost" | "LSTM" | "Chronos"


@dataclass(frozen=True)
class ForecastConfig:
    """Immutable snapshot of sidebar configuration at the moment a forecast runs."""

    model: ModelName = "Prophet"
    horizon: int = 30
    ci_level: float = 0.95  # 0.80 or 0.95
    price_col: str = "Close"
    # BTC is 24/7 so there are no genuine gaps; "fill" is the only strategy
    # that keeps ARIMA / XGBoost / LSTM / Chronos semantically correct and
    # Prophet tolerates it. No longer exposed in the sidebar as of Phase 6.
    gap_strategy: str = "fill"
    sma_periods: tuple[int, ...] = field(default_factory=lambda: (20, 50))
    ema_spans: tuple[int, ...] = field(default_factory=lambda: (12, 26))
    # Prophet-specific toggles. Defaults match models/prophet_model.py —
    # evidence-backed OFF for BTC (Liu & Serletis 2024; Coinbase Research 2025)
    # but user-overridable via the sidebar.
    prophet_weekly_seasonality: bool = False
    prophet_yearly_seasonality: bool = False
    prophet_use_halving_regressor: bool = True

    @classmethod
    def from_session_state(cls, ss: dict[str, Any]) -> ForecastConfig:
        """Build a config from a Streamlit ``st.session_state`` snapshot.

        Missing keys fall back to class defaults. The ``ci`` widget stores a
        string like ``"95%"``; we convert to a float here.
        """
        ci_raw = ss.get("ci", "95%")
        ci_level = float(str(ci_raw).rstrip("%")) / 100.0 if isinstance(ci_raw, str) else float(ci_raw)
        return cls(
            model=str(ss.get("model", cls.model)),
            horizon=int(ss.get("horizon", cls.horizon)),
            ci_level=ci_level,
            price_col=str(ss.get("price_col", cls.price_col)),
            gap_strategy=str(ss.get("gap_strategy", cls.gap_strategy)),
            sma_periods=tuple(ss.get("sma_periods", (20, 50))),
            ema_spans=tuple(ss.get("ema_spans", (12, 26))),
            prophet_weekly_seasonality=bool(ss.get("prophet_weekly", cls.prophet_weekly_seasonality)),
            prophet_yearly_seasonality=bool(ss.get("prophet_yearly", cls.prophet_yearly_seasonality)),
            prophet_use_halving_regressor=bool(
                ss.get("prophet_halving", cls.prophet_use_halving_regressor)
            ),
        )

    @property
    def alpha(self) -> float:
        """One-sided tail probability for quantile-regression models.

        For a two-sided CI at level ``ci_level``, each tail holds
        ``(1 - ci_level) / 2`` of the mass — e.g. 95% CI → α=0.025.
        """
        return (1.0 - self.ci_level) / 2.0
