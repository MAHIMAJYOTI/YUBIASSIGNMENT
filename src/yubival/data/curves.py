"""Nelson-Siegel evaluation.

The same function builds the risk-free curve and the rating-level spread
curve. At a vanishing tenor the load factors have the limits

    (1 - exp(-x)) / x -> 1,    exp(-x) -> 1,    x = tenor / tau,

so ``r(0) = beta0 + beta1``. The singular expression is not evaluated at zero.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def nelson_siegel(
    tenor_years: FloatArray | float,
    beta0: FloatArray | float,
    beta1: FloatArray | float,
    beta2: FloatArray | float,
    tau: FloatArray | float,
) -> FloatArray:
    """Nelson-Siegel rate. All inputs broadcast to a common shape."""
    tenor = np.asarray(tenor_years, dtype=np.float64)
    level = np.asarray(beta0, dtype=np.float64)
    slope = np.asarray(beta1, dtype=np.float64)
    curve = np.asarray(beta2, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)
    if bool(np.any(tau_arr <= 0.0)):
        raise ValueError("tau must be positive")
    tenor_b, level_b, slope_b, curve_b, tau_b = np.broadcast_arrays(
        tenor, level, slope, curve, tau_arr
    )
    x = tenor_b / tau_b
    factor = np.ones_like(x, dtype=np.float64)
    decay = np.ones_like(x, dtype=np.float64)
    mask = tenor_b > 1e-8
    if bool(np.any(mask)):
        x_use = x[mask]
        factor[mask] = (1.0 - np.exp(-x_use)) / x_use
        decay[mask] = np.exp(-x_use)
    rated: FloatArray = level_b + slope_b * factor + curve_b * (factor - decay)
    return rated
