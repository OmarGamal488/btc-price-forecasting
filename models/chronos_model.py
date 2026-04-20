"""Chronos engine — foundation-model paradigm (§5 Phase 8 of the project doc).

Amazon Chronos is a **zero-shot** time-series forecasting model: a T5-style
transformer pretrained on ~1 trillion tokens from thousands of public time
series. We don't fit anything on BTC — we just feed the history in and let
the model predict.

Default model: **Chronos-T5 (small)** — the original sample-based
Amazon Chronos. Returns autoregressive samples from the learned output
distribution and extracts quantiles from them; supports any quantile
level (no training-grid clipping). T5 is slower than Chronos-Bolt but
more flexible for arbitrary CI widths.

Alternative: pass ``chronos_model_name="amazon/chronos-bolt-small"`` to
use the faster 2024 Bolt variant, which is a direct quantile regressor.
Bolt is fast but clips CI requests outside its trained q0.1–q0.9 grid.
Both share the ``predict_quantiles`` API via ``BaseChronosPipeline``.

Caveats
-------
- First call downloads model weights (~50-200 MB) to the HF cache.
- Context length cap of 512 tokens. Longer histories are truncated to
  the last 512 closes; ``context_truncated`` flag surfaces in artifacts.
- No feature engineering. Only raw close prices enter the model.
- Quantile interpolation: Chronos-Bolt was trained on q∈{0.1, …, 0.9}.
  Requests **outside** that grid (e.g. 95% CI → q=0.025/q=0.975) are
  **clipped** by the library to the trained min/max. In effect, any CI
  level ≥ 80% yields the same q0.1/q0.9 band. CI requests **inside**
  the grid (e.g. 50% CI → q0.25/q0.75) interpolate normally.
  ``clipped_to_training_grid`` surfaces in hyperparams so the UI can
  warn the user.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch

from .base import ForecastResult

DEFAULT_MODEL_NAME = "amazon/chronos-t5-small"
# Chronos-T5 encoder max context length (same for Bolt).
CONTEXT_MAX_LEN = 512


def fit_and_forecast(
    df_clean: pd.DataFrame,
    horizon: int,
    ci_level: float = 0.95,
    chronos_model_name: str = DEFAULT_MODEL_NAME,
) -> ForecastResult:
    """Zero-shot forecast from a pretrained Chronos / Chronos-Bolt model.

    Parameters
    ----------
    df_clean
        Cleaned daily OHLCV frame; must contain ``date`` and ``close``.
    horizon
        Number of future days to predict.
    ci_level
        Two-sided CI level. Quantiles are ``(1-ci_level)/2`` and its
        complement. 80% hits the training grid exactly; 95% extrapolates.
    chronos_model_name
        HuggingFace repo ID. Bolt variants (``amazon/chronos-bolt-*``) are
        fastest; T5 variants (``amazon/chronos-t5-*``) are the original
        sample-based models.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if "date" not in df_clean.columns or "close" not in df_clean.columns:
        raise ValueError("df_clean must have 'date' and 'close' columns")

    # Lazy import so the rest of the app doesn't pay the chronos cost.
    from chronos import BaseChronosPipeline

    close = df_clean["close"].astype(float).to_numpy()
    full_len = int(len(close))
    truncated = False
    if full_len > CONTEXT_MAX_LEN:
        close = close[-CONTEXT_MAX_LEN:]
        truncated = True
    context = torch.tensor(close, dtype=torch.float32)

    alpha = (1.0 - ci_level) / 2.0
    quantile_levels = [alpha, 0.5, 1.0 - alpha]
    # Chronos-Bolt training grid is [0.1, 0.9]. Anything outside gets clipped
    # to the boundary — flag it in the returned hyperparams so the UI can
    # surface "effective CI is 80%, not 95%" to the user.
    is_bolt = "bolt" in chronos_model_name.lower()
    clipped = is_bolt and (alpha < 0.1 - 1e-9 or 1.0 - alpha > 0.9 + 1e-9)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = BaseChronosPipeline.from_pretrained(
            chronos_model_name,
            device_map="cpu",
            dtype=torch.float32,
        )
        # predict_quantiles returns (quantiles, mean) — both shaped
        # [batch, prediction_length, num_quantiles] and [batch, prediction_length].
        quantiles_tensor, mean_tensor = pipe.predict_quantiles(
            context,
            prediction_length=int(horizon),
            quantile_levels=quantile_levels,
        )

    # Drop the single-batch dimension.
    q_np: np.ndarray = quantiles_tensor[0].detach().cpu().numpy().astype(np.float64)
    mean_np: np.ndarray = mean_tensor[0].detach().cpu().numpy().astype(np.float64)
    # q_np shape: [prediction_length, 3] → [lo, median, hi]
    lower_arr = q_np[:, 0]
    median_arr = q_np[:, 1]
    upper_arr = q_np[:, 2]
    # Use the mean as point (Bolt's native point forecast). Median is also
    # exposed in artifacts for readers who prefer a robust central tendency.
    point_arr = mean_np

    # Clip invariants (rare float-ulp issue around very narrow bands).
    lower_arr = np.minimum(lower_arr, point_arr)
    upper_arr = np.maximum(upper_arr, point_arr)

    last_date = df_clean["date"].max()
    future_idx = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    point = pd.Series(point_arr, index=future_idx, name="point")
    lower = pd.Series(lower_arr, index=future_idx, name="lower")
    upper = pd.Series(upper_arr, index=future_idx, name="upper")

    hyperparams: dict[str, Any] = {
        "chronos_model": chronos_model_name,
        "variant": "bolt" if is_bolt else "t5",
        "context_length_used": int(len(close)),
        "context_length_full": full_len,
        "context_truncated": truncated,
        "zero_shot": True,
        "quantile_levels": quantile_levels,
        "clipped_to_training_grid": bool(clipped),
    }
    artifacts: dict[str, Any] = {
        "quantile_matrix": q_np,  # [horizon, 3] — lo / median / hi
        "median_forecast": median_arr,
        "zero_shot": True,
        "context_truncated": truncated,
        "model_checkpoint": chronos_model_name,
    }
    return ForecastResult(
        point=point,
        lower=lower,
        upper=upper,
        ci_level=ci_level,
        model_name="Chronos",
        hyperparams=hyperparams,
        artifacts=artifacts,
    )


__all__ = ["fit_and_forecast", "DEFAULT_MODEL_NAME", "CONTEXT_MAX_LEN"]
