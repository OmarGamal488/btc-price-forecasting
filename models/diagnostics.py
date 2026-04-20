"""Post-fit residual diagnostics — shared by every model that produces residuals.

Two classical Box-Jenkins tests:

- **Ljung-Box** — are the residuals white noise? H₀: no autocorrelation up to
  lag ``lags``. p < 0.05 → model left exploitable structure in the residuals.
- **Jarque-Bera** — are the residuals normally distributed? H₀: residuals ~
  N(μ, σ²). p < 0.05 → confidence intervals built on a Gaussian assumption
  are miscalibrated (usually too narrow on heavy-tailed financial data).

Both tests are reported as (statistic, p-value) pairs plus the sample
moments (mean, std, skew, kurtosis) so the Explainability tab can tell the
user exactly why a test failed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.stats.diagnostic import acorr_ljungbox

DEFAULT_LB_LAGS = 10  # conventional for daily financial data (Box-Jenkins §8.2)


@dataclass(frozen=True)
class ResidualDiagnostics:
    """Flat record of post-fit residual tests.

    Fields with ``nan`` p-values signal a skipped test (insufficient samples).
    """

    n: int
    mean: float
    std: float
    skew: float
    kurtosis: float  # Fisher (excess): 0 = Gaussian, > 0 = fat-tailed
    ljung_box_stat: float
    ljung_box_pvalue: float
    ljung_box_lags: int
    jarque_bera_stat: float
    jarque_bera_pvalue: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "mean": self.mean,
            "std": self.std,
            "skew": self.skew,
            "kurtosis": self.kurtosis,
            "ljung_box_stat": self.ljung_box_stat,
            "ljung_box_pvalue": self.ljung_box_pvalue,
            "ljung_box_lags": self.ljung_box_lags,
            "jarque_bera_stat": self.jarque_bera_stat,
            "jarque_bera_pvalue": self.jarque_bera_pvalue,
        }

    @property
    def lb_passes(self) -> bool:
        """True if Ljung-Box fails to reject white-noise null at α=0.05."""
        return self.ljung_box_pvalue >= 0.05

    @property
    def jb_passes(self) -> bool:
        """True if Jarque-Bera fails to reject normality null at α=0.05."""
        return self.jarque_bera_pvalue >= 0.05


def compute(residuals: pd.Series | np.ndarray, lags: int = DEFAULT_LB_LAGS) -> ResidualDiagnostics:
    """Run Ljung-Box + Jarque-Bera on a residual series.

    Parameters
    ----------
    residuals
        Model residuals. NaNs are dropped; diffuse-initialisation junk at
        the head of an ARIMA residual series should be trimmed upstream.
    lags
        Ljung-Box lag count. Default 10 — standard for daily data.

    Returns
    -------
    ResidualDiagnostics
        Statistics, p-values, and sample moments. Never raises on empty or
        degenerate input — returns ``nan`` p-values instead so the caller
        can display "n/a" rather than crash.
    """
    r = pd.Series(residuals).astype(float).dropna().to_numpy()
    n = int(len(r))
    if n < 3:
        return ResidualDiagnostics(
            n=n, mean=float("nan"), std=float("nan"),
            skew=float("nan"), kurtosis=float("nan"),
            ljung_box_stat=float("nan"), ljung_box_pvalue=float("nan"),
            ljung_box_lags=lags,
            jarque_bera_stat=float("nan"), jarque_bera_pvalue=float("nan"),
        )

    mean = float(np.mean(r))
    std = float(np.std(r, ddof=1)) if n > 1 else float("nan")
    skew = float(scipy_stats.skew(r, bias=False)) if n > 2 else float("nan")
    kurt = float(scipy_stats.kurtosis(r, fisher=True, bias=False)) if n > 3 else float("nan")

    # Ljung-Box needs at least lags+1 points; cap lags at n-1 for short series.
    lb_lags = int(min(lags, max(1, n - 1)))
    try:
        lb_result = acorr_ljungbox(r, lags=[lb_lags], return_df=True)
        lb_stat = float(lb_result["lb_stat"].iloc[0])
        lb_p = float(lb_result["lb_pvalue"].iloc[0])
    except Exception:
        lb_stat = float("nan")
        lb_p = float("nan")

    # Jarque-Bera needs at least 2 samples and a non-zero variance.
    try:
        if std is not None and std > 0:
            jb_result = scipy_stats.jarque_bera(r)
            jb_stat = float(jb_result.statistic)
            jb_p = float(jb_result.pvalue)
        else:
            jb_stat = float("nan")
            jb_p = float("nan")
    except Exception:
        jb_stat = float("nan")
        jb_p = float("nan")

    return ResidualDiagnostics(
        n=n, mean=mean, std=std, skew=skew, kurtosis=kurt,
        ljung_box_stat=lb_stat, ljung_box_pvalue=lb_p, ljung_box_lags=lb_lags,
        jarque_bera_stat=jb_stat, jarque_bera_pvalue=jb_p,
    )


__all__ = ["ResidualDiagnostics", "compute", "DEFAULT_LB_LAGS"]
