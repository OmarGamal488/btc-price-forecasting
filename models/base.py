"""Common forecast result type used by every model module.

Each model's ``fit_and_forecast`` returns a :class:`ForecastResult` so the
Streamlit layer, MLflow logger, and backtesting harness can all consume a
uniform output. Model-specific extras (Prophet components, ARIMA order, LSTM
loss curve, SHAP data) live in ``artifacts``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    """Standardised forecast output.

    Attributes
    ----------
    point
        Point forecast indexed by future dates, length == horizon.
    lower, upper
        Confidence interval bounds at ``ci_level``. Same index as ``point``.
    ci_level
        Nominal confidence level (e.g. 0.95 for a 95% interval).
    model_name
        Human-readable model name: "ARIMA", "Prophet", "XGBoost", "LSTM",
        "Chronos".
    hyperparams
        Flat dict of hyperparameters — logged verbatim by MLflow.
    artifacts
        Model-specific extras that don't fit the CI shape. Reserved keys:
        ``components`` (Prophet), ``aic``/``order`` (ARIMA),
        ``loss_curve`` (LSTM), ``quantiles`` (Chronos),
        ``shap_values`` (XGBoost).
    fitted_at
        When the fit finished — stamped at construction time.
    """

    point: pd.Series
    lower: pd.Series
    upper: pd.Series
    ci_level: float
    model_name: str
    hyperparams: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    fitted_at: datetime = field(default_factory=datetime.utcnow)

    def __post_init__(self) -> None:
        # Core shape contract. Violations here mean something's wrong with the
        # model module — better to fail loudly than propagate junk downstream.
        if not (len(self.point) == len(self.lower) == len(self.upper)):
            raise ValueError(
                f"shape mismatch: point={len(self.point)}, "
                f"lower={len(self.lower)}, upper={len(self.upper)}"
            )
        if not (0.0 < self.ci_level < 1.0):
            raise ValueError(f"ci_level must be in (0, 1); got {self.ci_level!r}")
        # Allow tiny float slop (quantile rounding near zero-width intervals).
        tol = 1e-6
        if np.any(self.lower.to_numpy() > self.point.to_numpy() + tol):
            raise ValueError("lower bound exceeds point forecast on some dates")
        if np.any(self.upper.to_numpy() + tol < self.point.to_numpy()):
            raise ValueError("upper bound is below point forecast on some dates")

    @property
    def horizon(self) -> int:
        return len(self.point)

    def to_frame(self) -> pd.DataFrame:
        """Wide DataFrame convenient for plotting / CSV export."""
        return pd.DataFrame(
            {"point": self.point, "lower": self.lower, "upper": self.upper},
            index=self.point.index,
        )

    def summary(self) -> dict[str, Any]:
        """Minimal dict for status cards / log lines."""
        return {
            "model": self.model_name,
            "horizon": self.horizon,
            "ci_level": self.ci_level,
            "start": self.point.index.min(),
            "end": self.point.index.max(),
            "point_first": float(self.point.iloc[0]),
            "point_last": float(self.point.iloc[-1]),
            "band_mean_pct": float(((self.upper - self.lower) / self.point).mean()),
        }
