"""Rolling (time-local) conformal calibration.

Static CQR reads ``Q`` from scores on a fixed calibration window. When the
base model goes stale or the regime moves, later rows stop being
exchangeable with that window and coverage drifts. Rolling CQR keeps the
base quantile model fixed and recomputes ``Q`` for each valuation date
``d`` from the most recent labelled rows:

    W(d) = { labelled rows j : d - window_days <= as_of_j < d },
    Q(d) = conformal_quantile( E_j for j in W(d), alpha ).

Only labels dated strictly before ``d`` enter ``W(d)``, so a valuation on
``d`` never uses an outcome from ``d`` or later. In this simulation a label is
the latent true spread, which is assumed to become known after its as-of
date. If ``W(d)`` has fewer than ``rolling_min_points`` rows, ``Q(d)`` falls back
to the static pooled calibration scores.

The guarantee is exchangeability within the window: the rows on ``d`` should
look like the rows of the last ``window_days``. Right after a regime break
the window still holds pre-break rows, so coverage dips until the window
has rolled past the break.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.cqr import CQRModel, conformal_quantile, conformity_scores

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ScoreHistory:
    """Conformity scores of labelled rows, sorted by as-of date."""

    dates: IntArray
    scores: dict[float, FloatArray]
    static: dict[float, FloatArray]


def score_history(
    model: CQRModel, history: pd.DataFrame, quantiles: FloatArray | None = None
) -> ScoreHistory:
    """Scores of every labelled history row under the model's base band."""
    regressors = model.regressors
    if regressors is None:
        raise RuntimeError("model is not fitted")
    config = model.config
    static = {alpha: model.calibration_scores(alpha) for alpha in config.alphas}
    if len(history) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return ScoreHistory(np.zeros(0, dtype=np.int64), {a: empty for a in config.alphas}, static)
    ordinal = np.array([d.toordinal() for d in history["as_of"]], dtype=np.int64)
    order = np.argsort(ordinal, kind="stable")
    if quantiles is None:
        quantiles = model.base_quantiles(history)
    y = history[LABEL_COLUMN].to_numpy(dtype=np.float64)
    scores: dict[float, FloatArray] = {}
    for alpha in config.alphas:
        lower = quantiles[:, regressors.column(alpha / 2.0)]
        upper = quantiles[:, regressors.column(1.0 - alpha / 2.0)]
        scores[alpha] = conformity_scores(lower, upper, y)[order]
    return ScoreHistory(ordinal[order], scores, static)


def window_scores(history: ScoreHistory, alpha: float, day: date, config: Config) -> FloatArray:
    """Scores with ``day - window <= as_of < day``, or the static scores if too few."""
    start = (day - timedelta(days=config.rolling_window_days)).toordinal()
    lo = int(np.searchsorted(history.dates, start, side="left"))
    hi = int(np.searchsorted(history.dates, day.toordinal(), side="left"))
    if hi - lo < config.rolling_min_points:
        return history.static[alpha]
    return history.scores[alpha][lo:hi]


class RollingCQR:
    """Pooled CQR whose correction is recomputed per date from recent labels.

    ``history`` is every labelled row the model may learn from, typically the
    calibration split plus earlier test dates. Rows dated on or after a
    valuation date are ignored for that date.
    """

    def __init__(
        self,
        model: CQRModel,
        history: pd.DataFrame | ScoreHistory,
        quantiles: FloatArray | None = None,
    ) -> None:
        if model.mondrian:
            raise ValueError("RollingCQR wraps a pooled CQR model")
        self.model = model
        self.config = model.config
        self.history = (
            history
            if isinstance(history, ScoreHistory)
            else score_history(model, history, quantiles)
        )

    def corrections(self, rows: pd.DataFrame, alpha: float) -> FloatArray:
        as_of = rows["as_of"].to_numpy()
        out = np.empty(len(rows))
        for day in sorted(set(as_of.tolist())):
            mask = as_of == day
            out[mask] = conformal_quantile(
                window_scores(self.history, alpha, day, self.config), alpha
            )
        return out

    def predict(self, rows: pd.DataFrame, quantiles: FloatArray | None = None) -> pd.DataFrame:
        if quantiles is None:
            quantiles = self.model.base_quantiles(rows)
        corrections = {alpha: self.corrections(rows, alpha) for alpha in self.config.alphas}
        return self.model.assemble(rows, quantiles, corrections)
