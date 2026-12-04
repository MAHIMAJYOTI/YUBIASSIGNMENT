"""Matrix pricing baseline.

Fit. Training trade spreads are grouped by rating ``r`` and tenor bucket
``k``. Each cell stores the median spread ``m_rk`` and the median tenor
``t_rk`` of its trades, which becomes the interpolation anchor. A cell with
fewer than ``min_bucket_trades`` trades borrows from the nearest rating that
has enough trades in the same bucket; if two ratings are equally near, the
two are averaged. A bucket with no data in any rating is skipped.

Predict. For a bond of rating ``r`` and tenor ``T`` the point spread is the
piecewise-linear interpolation of ``(t_rk, m_rk)`` across buckets, held flat
outside the first and last anchor.

Intervals. On the calibration set the residual is ``e = y - m(r, T)``, with
``y`` the true spread. For miscoverage ``alpha`` the interval is

    [m + min(Q_{alpha/2}(e), 0),  m + max(Q_{1 - alpha/2}(e), 0)],

with ``Q`` the empirical quantile over the row's (rating, bucket) cell, or
the rating, or all residuals, whichever is the first level with at least
``min_bucket_residuals`` rows. Clamping at zero keeps ``lower <= point <=
upper``. Quantiles are monotone in their level and every alpha uses the same
residual set, so the 80% interval sits inside the 90%, which sits inside
the 95%. These are plain empirical intervals, without a conformal
finite-sample correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.price_mapping import project_spread_support

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class _Quantiles:
    lower: FloatArray
    upper: FloatArray


class MatrixBaseline:
    """Rating x tenor median spread with empirical residual intervals.

    ``fit`` takes training trades (``rating``, ``tenor_years``,
    ``spread_bps``). ``calibrate`` takes labelled calibration rows
    (``rating``, ``tenor_years`` and the label). ``predict`` needs both.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._anchors: list[tuple[FloatArray, FloatArray]] | None = None
        self._cell: dict[tuple[int, int], _Quantiles] = {}
        self._rating: dict[int, _Quantiles] = {}
        self._global: _Quantiles | None = None

    def fit(self, trades: pd.DataFrame) -> MatrixBaseline:
        cfg = self.config
        rating = self._rating_codes(trades["rating"])
        tenor = trades["tenor_years"].to_numpy(dtype=np.float64)
        spread = trades["spread_bps"].to_numpy(dtype=np.float64)
        bucket = self._buckets(tenor)
        n_ratings = len(cfg.ratings)
        n_buckets = len(cfg.tenor_bucket_edges)
        median = np.full((n_ratings, n_buckets), np.nan)
        anchor = np.full((n_ratings, n_buckets), np.nan)
        for r in range(n_ratings):
            for k in range(n_buckets):
                mask = (rating == r) & (bucket == k)
                if int(mask.sum()) >= cfg.min_bucket_trades:
                    median[r, k] = float(np.median(spread[mask]))
                    anchor[r, k] = float(np.median(tenor[mask]))
        filled_median, filled_anchor = _borrow_from_nearest(median, anchor)
        anchors: list[tuple[FloatArray, FloatArray]] = []
        for r in range(n_ratings):
            ok = np.isfinite(filled_median[r])
            if not bool(ok.any()):
                raise ValueError(f"no training trades for any bucket of {cfg.ratings[r]}")
            t = filled_anchor[r, ok]
            v = filled_median[r, ok]
            order = np.argsort(t, kind="stable")
            anchors.append((t[order], v[order]))
        self._anchors = anchors
        return self

    def calibrate(self, rows: pd.DataFrame) -> MatrixBaseline:
        cfg = self.config
        rating = self._rating_codes(rows["rating"])
        tenor = rows["tenor_years"].to_numpy(dtype=np.float64)
        residual = rows[LABEL_COLUMN].to_numpy(dtype=np.float64) - self._point(rating, tenor)
        bucket = self._buckets(tenor)
        if residual.size < 1:
            raise ValueError("calibration set is empty")
        self._global = self._quantiles(residual)
        self._rating = {}
        self._cell = {}
        for r in range(len(cfg.ratings)):
            in_rating = rating == r
            if int(in_rating.sum()) >= cfg.min_bucket_residuals:
                self._rating[r] = self._quantiles(residual[in_rating])
            for k in range(len(cfg.tenor_bucket_edges)):
                in_cell = in_rating & (bucket == k)
                if int(in_cell.sum()) >= cfg.min_bucket_residuals:
                    self._cell[(r, k)] = self._quantiles(residual[in_cell])
        return self

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        fallback = self._global
        if fallback is None:
            raise RuntimeError("call fit and calibrate before predict")
        rating = self._rating_codes(rows["rating"])
        tenor = rows["tenor_years"].to_numpy(dtype=np.float64)
        if not bool(np.all(np.isfinite(tenor))):
            raise ValueError("tenor_years must be finite")
        point = self._point(rating, tenor)
        bucket = self._buckets(tenor)
        n_alpha = len(self.config.alphas)
        q_low = np.empty((len(point), n_alpha))
        q_high = np.empty((len(point), n_alpha))
        for i, (r, k) in enumerate(zip(rating.tolist(), bucket.tolist(), strict=True)):
            q = self._cell.get((r, k)) or self._rating.get(r) or fallback
            q_low[i] = q.lower
            q_high[i] = q.upper
        out: dict[str, FloatArray] = {"spread_bps": point}
        for j, level in enumerate(self.config.coverage_levels()):
            out[f"lower_{level}"] = point + np.minimum(q_low[:, j], 0.0)
            out[f"upper_{level}"] = point + np.maximum(q_high[:, j], 0.0)
        return project_spread_support(
            pd.DataFrame(out, index=rows.index), self.config.coverage_levels()
        )

    def predict_point(self, rows: pd.DataFrame) -> FloatArray:
        """Interpolated matrix spread only; needs ``fit`` but not ``calibrate``."""
        rating = self._rating_codes(rows["rating"])
        return self._point(rating, rows["tenor_years"].to_numpy(dtype=np.float64))

    def _point(self, rating: IntArray, tenor: FloatArray) -> FloatArray:
        if self._anchors is None:
            raise RuntimeError("call fit before predicting")
        point = np.empty(len(tenor))
        for r, (t, v) in enumerate(self._anchors):
            mask = rating == r
            if bool(mask.any()):
                point[mask] = np.interp(tenor[mask], t, v)
        return point

    def _quantiles(self, residual: FloatArray) -> _Quantiles:
        alphas = np.asarray(self.config.alphas)
        return _Quantiles(
            lower=np.quantile(residual, alphas / 2.0),
            upper=np.quantile(residual, 1.0 - alphas / 2.0),
        )

    def _buckets(self, tenor: FloatArray) -> IntArray:
        edges = np.asarray(self.config.tenor_bucket_edges)
        index = np.searchsorted(edges, tenor, side="right") - 1
        return np.clip(index, 0, len(edges) - 1).astype(np.int64)

    def _rating_codes(self, ratings: pd.Series) -> IntArray:
        lookup = {label: k for k, label in enumerate(self.config.ratings)}
        labels = [str(v) for v in ratings]
        bad = sorted(set(labels) - set(lookup))
        if bad:
            raise ValueError(f"unknown ratings: {bad}")
        return np.array([lookup[v] for v in labels], dtype=np.int64)


def _borrow_from_nearest(median: FloatArray, anchor: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Fill empty (rating, bucket) cells from the nearest populated rating."""
    filled_median = median.copy()
    filled_anchor = anchor.copy()
    n_ratings, n_buckets = median.shape
    for k in range(n_buckets):
        donors = np.flatnonzero(np.isfinite(median[:, k]))
        if donors.size == 0:
            continue
        for r in range(n_ratings):
            if np.isfinite(median[r, k]):
                continue
            distance = np.abs(donors - r)
            nearest = donors[distance == distance.min()]
            filled_median[r, k] = float(median[nearest, k].mean())
            filled_anchor[r, k] = float(anchor[nearest, k].mean())
    return filled_median, filled_anchor
