"""Point and interval metrics, in basis points.

With truth ``y``, point ``m`` and interval ``[l, u]`` at miscoverage ``a``:

- MAE ``= mean |y - m|`` and RMSE ``= sqrt(mean (y - m)^2)``.
- Coverage ``= mean 1{l <= y <= u}``.
- Width ``= mean (u - l)``.
- Pinball loss at level ``tau`` for prediction ``q``:
  ``rho_tau(y - q) = max(tau (y - q), (tau - 1)(y - q))``. The reported
  value averages the 0.5 loss of the point and the ``a/2`` and ``1 - a/2``
  losses of every interval endpoint.
- Interval (Winkler) score, ``S = (u - l) + (2/a)(l - y) 1{y < l}
  + (2/a)(y - u) 1{y > u}``. It is a proper scoring rule; lower is better.
- Binomial tolerance: with ``n`` rows at nominal ``p``, the 3-sigma band is
  ``p - 3 sqrt(p (1 - p) / n)``. It assumes independent rows, which bonds
  on the same date are not, so it is an optimistic yardstick.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config

FloatArray = NDArray[np.float64]


def pinball(y: FloatArray, q: FloatArray, tau: float) -> float:
    diff = y - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def interval_score(y: FloatArray, lower: FloatArray, upper: FloatArray, alpha: float) -> float:
    below = np.where(y < lower, lower - y, 0.0)
    above = np.where(y > upper, y - upper, 0.0)
    return float(np.mean((upper - lower) + (2.0 / alpha) * (below + above)))


def binomial_floor(nominal: float, n: int, sigma: float) -> float:
    """``nominal - sigma * sqrt(nominal (1 - nominal) / n)``."""
    return nominal - sigma * math.sqrt(nominal * (1.0 - nominal) / max(n, 1))


def summarize(y: FloatArray, predictions: pd.DataFrame, config: Config) -> dict[str, float]:
    """All scalar metrics for one model on one slice."""
    point = predictions["spread_bps"].to_numpy(dtype=np.float64)
    error = y - point
    out: dict[str, float] = {
        "n": float(len(y)),
        "mae_bps": float(np.mean(np.abs(error))),
        "rmse_bps": float(np.sqrt(np.mean(error**2))),
    }
    losses = [pinball(y, point, 0.5)]
    for alpha, level in zip(config.alphas, config.coverage_levels(), strict=True):
        lower = predictions[f"lower_{level}"].to_numpy(dtype=np.float64)
        upper = predictions[f"upper_{level}"].to_numpy(dtype=np.float64)
        out[f"coverage_{level}"] = float(np.mean((y >= lower) & (y <= upper)))
        out[f"width_{level}_bps"] = float(np.mean(upper - lower))
        out[f"interval_score_{level}"] = interval_score(y, lower, upper, alpha)
        losses.append(pinball(y, lower, alpha / 2.0))
        losses.append(pinball(y, upper, 1.0 - alpha / 2.0))
    out["pinball_bps"] = float(np.mean(losses))
    return out


def coverage_by(
    y: FloatArray,
    predictions: pd.DataFrame,
    groups: pd.Series,
    level: int,
) -> pd.DataFrame:
    """Coverage, mean width and count per group at one nominal level."""
    lower = predictions[f"lower_{level}"].to_numpy(dtype=np.float64)
    upper = predictions[f"upper_{level}"].to_numpy(dtype=np.float64)
    frame = pd.DataFrame(
        {
            "group": groups.to_numpy(),
            "covered": ((y >= lower) & (y <= upper)).astype(np.float64),
            "width": upper - lower,
        }
    )
    grouped = frame.groupby("group", sort=True)
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "coverage": grouped["covered"].mean(),
            "mean_width_bps": grouped["width"].mean(),
            "median_width_bps": grouped["width"].median(),
        }
    )
