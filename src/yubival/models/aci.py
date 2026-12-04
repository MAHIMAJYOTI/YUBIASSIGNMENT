"""Adaptive conformal inference (Gibbs and Candes, 2021).

The base CQR band stays fixed. Two things set the correction on date ``t``:

- a score set ``E_t``, either the static calibration scores or, when a
  scored ``history`` is given, the rolling window of scores dated in
  ``[t - window, t)`` (see :mod:`yubival.models.rolling`); and
- an adaptive level ``alpha_t``.

Then ``Q_t = conformal_quantile(E_t, alpha_t)`` (``+inf`` if ``alpha_t`` is too
small for the window size), and every row on that date shares ``alpha_t``.
Once the date's true spreads are known, its miscoverage rate ``err_t`` drives

    alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), alpha_min, alpha_max).

Updating once per date, not once per row, means no row's interval depends
on another bond's outcome from the same date, which would not be known at
quoting time. Because every bond on a date contributes to one step, gamma
here is a per-date step size and is larger than the per-observation values
used in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.cqr import CQRModel, conformal_quantile
from yubival.models.rolling import ScoreHistory, window_scores

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ACIResult:
    """Per-row intervals plus the per-date alpha path."""

    lower: FloatArray
    upper: FloatArray
    covered: NDArray[np.bool_]
    dates: list[object]
    alpha_path: FloatArray
    date_miscoverage: FloatArray
    correction: FloatArray

    @property
    def date_ordinals(self) -> NDArray[np.int64]:
        return np.array([cast(date, d).toordinal() for d in self.dates], dtype=np.int64)


def run_aci(
    model: CQRModel,
    rows: pd.DataFrame,
    alpha: float,
    config: Config,
    history: ScoreHistory | None = None,
    quantiles: FloatArray | None = None,
) -> ACIResult:
    """Online ACI over ``rows`` ordered by ``as_of``. Results follow row order.

    ``history`` comes from :func:`yubival.models.rolling.score_history`; when it is
    omitted, every date uses the static calibration scores.
    """
    if len(rows) == 0:
        raise ValueError("ACI needs at least one row")
    regressors = model.regressors
    if regressors is None:
        raise RuntimeError("model is not fitted")
    scores = history
    static = model.calibration_scores(alpha)
    if quantiles is None:
        quantiles = model.base_quantiles(rows)
    base_lower = quantiles[:, regressors.column(alpha / 2.0)]
    base_upper = quantiles[:, regressors.column(1.0 - alpha / 2.0)]
    median = quantiles[:, regressors.column(0.5)]
    y = rows[LABEL_COLUMN].to_numpy(dtype=np.float64)
    as_of = rows["as_of"].to_numpy()
    dates = sorted(set(as_of.tolist()))

    lower = np.empty(len(rows))
    upper = np.empty(len(rows))
    correction = np.empty(len(rows))
    alpha_path = np.empty(len(dates))
    miscoverage = np.empty(len(dates))
    alpha_t = alpha
    for step, day in enumerate(dates):
        mask = as_of == day
        pool = static if scores is None else window_scores(scores, alpha, day, config)
        # Slack widens Q slightly relative to plain ACI (chosen on seed 43).
        level = max(config.aci_alpha_min, alpha_t - config.aci_alpha_slack)
        q = conformal_quantile(pool, level)
        correction[mask] = q
        lower[mask] = np.minimum(base_lower[mask] - q, median[mask])
        upper[mask] = np.maximum(base_upper[mask] + q, median[mask])
        err = float(np.mean((y[mask] < lower[mask]) | (y[mask] > upper[mask])))
        alpha_path[step] = alpha_t
        miscoverage[step] = err
        alpha_t = float(
            np.clip(
                alpha_t + config.aci_gamma * (alpha - err),
                config.aci_alpha_min,
                config.aci_alpha_max,
            )
        )
    covered = (y >= lower) & (y <= upper)
    return ACIResult(lower, upper, covered, dates, alpha_path, miscoverage, correction)


def aci_predictions(
    model: CQRModel,
    rows: pd.DataFrame,
    config: Config,
    history: ScoreHistory | None = None,
    quantiles: FloatArray | None = None,
) -> tuple[pd.DataFrame, dict[float, ACIResult]]:
    """Final nested intervals from ACI corrections at every level.

    Each level runs its own online ACI. The per-row corrections then go
    through :meth:`CQRModel.assemble`, which only widens, so the served
    intervals nest and contain the point estimate, exactly as in the API.
    """
    if quantiles is None:
        quantiles = model.base_quantiles(rows)
    results = {
        alpha: run_aci(model, rows, alpha, config, history=history, quantiles=quantiles)
        for alpha in config.alphas
    }
    corrections = {alpha: result.correction for alpha, result in results.items()}
    return model.assemble(rows, quantiles, corrections), results


def extended_alpha_path(result: ACIResult, alpha: float, config: Config) -> FloatArray:
    """The per-date alpha path plus the level after the last labelled date."""
    step = result.alpha_path[-1] + config.aci_gamma * (alpha - result.date_miscoverage[-1])
    final = float(np.clip(step, config.aci_alpha_min, config.aci_alpha_max))
    return np.append(result.alpha_path, final)


class AdaptiveRollingCQR:
    """ACI on rolling CQR scores, replaying a learned alpha path on any rows.

    ``alpha_paths[alpha][k]`` is the level for ``dates[k]`` (ordinals) and the
    final entry is the level after the last labelled date, as produced by
    :func:`extended_alpha_path`. A row valued on ``d`` uses the level of the
    first labelled date ``>= d``, which only depends on outcomes before ``d``.
    """

    def __init__(
        self,
        model: CQRModel,
        history: ScoreHistory,
        dates: NDArray[np.int64],
        alpha_paths: dict[float, FloatArray],
    ) -> None:
        self.model = model
        self.config = model.config
        self.history = history
        self.dates = dates
        self.alpha_paths = alpha_paths

    def alpha_at(self, alpha: float, day: date) -> float:
        k = int(np.searchsorted(self.dates, day.toordinal(), side="left"))
        return float(self.alpha_paths[alpha][k])

    def corrections(self, rows: pd.DataFrame, alpha: float) -> FloatArray:
        as_of = rows["as_of"].to_numpy()
        out = np.empty(len(rows))
        for day in sorted(set(as_of.tolist())):
            pool = window_scores(self.history, alpha, day, self.config)
            level = max(
                self.config.aci_alpha_min,
                self.alpha_at(alpha, day) - self.config.aci_alpha_slack,
            )
            out[as_of == day] = conformal_quantile(pool, level)
        return out

    def predict(self, rows: pd.DataFrame, quantiles: FloatArray | None = None) -> pd.DataFrame:
        if quantiles is None:
            quantiles = self.model.base_quantiles(rows)
        corrections = {alpha: self.corrections(rows, alpha) for alpha in self.config.alphas}
        return self.model.assemble(rows, quantiles, corrections)
