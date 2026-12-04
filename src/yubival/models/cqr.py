"""Conformalized quantile regression on credit spreads.

Base model. One LightGBM regressor per quantile level ``tau`` minimises the
pinball loss ``rho_tau(u) = max(tau u, (tau - 1) u)`` with ``u = y - q``.
The levels are ``alpha/2``, ``1 - alpha/2`` for every configured alpha, plus
0.5. Separately fitted quantiles can cross, so each row's predictions are
sorted (monotone rearrangement, Chernozhukov et al. 2010). Sorting never
increases pinball loss, and afterwards the bands for smaller alpha contain
those for larger alpha.

Conformal step (Romano, Patterson and Candes, 2019). On calibration rows,
with base band ``[q_lo, q_hi]`` for miscoverage ``alpha``, the score is

    E_i = max(q_lo(x_i) - y_i,  y_i - q_hi(x_i)).

With ``n`` scores and ``k = ceil((n + 1)(1 - alpha))``, ``Q`` is the k-th
smallest score (``+inf`` when ``k > n``). The interval ``[q_lo - Q, q_hi + Q]``
has marginal coverage of at least ``1 - alpha`` when calibration and test
rows are exchangeable. Mondrian CQR computes ``Q`` separately inside each
liquidity bucket, giving the same guarantee conditional on the bucket; a
bucket with fewer than ``mondrian_min_group`` rows uses the pooled ``Q``.

Post-processing. ``Q`` can be negative, which shrinks the band. Each final
interval is widened, never narrowed, to (a) contain the median and (b) nest
inside the next wider level. Widening cannot reduce coverage, so the
guarantee survives. The point estimate is the median clipped into the
narrowest final interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config
from yubival.features.point_in_time import FEATURE_COLUMNS, LABEL_COLUMN
from yubival.models.price_mapping import project_spread_support

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

GROUP_COLUMN: str = "liquidity_bucket"


def conformal_quantile(scores: FloatArray, alpha: float) -> float:
    """The ``ceil((n + 1)(1 - alpha))``-th smallest score, or ``+inf``."""
    n = int(scores.size)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def conformity_scores(lower: FloatArray, upper: FloatArray, y: FloatArray) -> FloatArray:
    """CQR score ``max(q_lo - y, y - q_hi)``; negative when y is strictly inside."""
    return np.maximum(lower - y, y - upper)


class QuantileRegressors:
    """One LightGBM booster per quantile level, with rearranged outputs."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.levels: tuple[float, ...] = config.quantile_levels()
        self._boosters: list[lgb.Booster] = []

    def fit(self, train: pd.DataFrame) -> QuantileRegressors:
        x = _design(train)
        y = train[LABEL_COLUMN].to_numpy(dtype=np.float64)
        self._boosters = []
        for tau in self.levels:
            dataset = lgb.Dataset(
                x, label=y, feature_name=list(FEATURE_COLUMNS), free_raw_data=False
            )
            booster = lgb.train(
                self._params(tau),
                dataset,
                num_boost_round=self.config.lgbm_n_estimators,
            )
            self._boosters.append(booster)
        return self

    def predict(self, rows: pd.DataFrame) -> FloatArray:
        """Quantile predictions, shape ``(n, len(levels))``, sorted per row."""
        if not self._boosters:
            raise RuntimeError("call fit before predict")
        x = _design(rows)
        raw = np.column_stack(
            [
                np.asarray(b.predict(x, num_threads=self.config.lgbm_num_threads))
                for b in self._boosters
            ]
        ).astype(np.float64)
        return np.sort(raw, axis=1)

    def model_strings(self) -> list[str]:
        """Serialised boosters, in level order (used to fingerprint the model)."""
        if not self._boosters:
            raise RuntimeError("call fit before model_strings")
        return [str(b.model_to_string()) for b in self._boosters]

    def column(self, tau: float) -> int:
        for k, level in enumerate(self.levels):
            if math.isclose(level, tau, abs_tol=1e-12):
                return k
        raise KeyError(f"quantile level {tau} was not fitted")

    def _params(self, tau: float) -> dict[str, object]:
        cfg = self.config
        return {
            "objective": "quantile",
            "alpha": tau,
            "learning_rate": cfg.lgbm_learning_rate,
            "num_leaves": cfg.lgbm_num_leaves,
            "min_child_samples": cfg.lgbm_min_child_samples,
            "subsample": cfg.lgbm_subsample,
            "subsample_freq": cfg.lgbm_subsample_freq,
            "colsample_bytree": cfg.lgbm_colsample_bytree,
            "reg_lambda": cfg.lgbm_reg_lambda,
            "num_threads": cfg.lgbm_num_threads,
            "seed": cfg.seed,
            "bagging_seed": cfg.seed,
            "feature_fraction_seed": cfg.seed,
            "data_random_seed": cfg.seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }


@dataclass
class _Calibration:
    pooled: dict[float, float] = field(default_factory=dict)
    by_group: dict[tuple[float, int], float] = field(default_factory=dict)
    scores: dict[float, FloatArray] = field(default_factory=dict)
    group_sizes: dict[int, int] = field(default_factory=dict)


class CQRModel:
    """Pooled or Mondrian (by liquidity bucket) conformalized quantile regression.

    ``fit(train, calibration)`` trains the quantile regressors on ``train``
    and conformalizes on ``calibration``. Pass ``regressors`` to reuse an
    already-trained set, e.g. to share one base model between the pooled
    and Mondrian variants.
    """

    def __init__(
        self,
        config: Config,
        *,
        mondrian: bool = False,
        regressors: QuantileRegressors | None = None,
    ) -> None:
        self.config = config
        self.mondrian = mondrian
        self.regressors = regressors
        self._calibration: _Calibration | None = None

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame) -> CQRModel:
        if self.regressors is None:
            self.regressors = QuantileRegressors(self.config).fit(train)
        self.calibrate(calibration)
        return self

    def calibrate(self, calibration: pd.DataFrame, quantiles: FloatArray | None = None) -> CQRModel:
        regressors = self._require_regressors()
        if len(calibration) == 0:
            raise ValueError("calibration set is empty")
        if quantiles is None:
            quantiles = regressors.predict(calibration)
        y = calibration[LABEL_COLUMN].to_numpy(dtype=np.float64)
        group = calibration[GROUP_COLUMN].to_numpy(dtype=np.int64)
        result = _Calibration()
        for g in np.unique(group).tolist():
            result.group_sizes[int(g)] = int((group == g).sum())
        for alpha in self.config.alphas:
            lower, upper = self._band(quantiles, alpha)
            scores = conformity_scores(lower, upper, y)
            result.scores[alpha] = scores
            result.pooled[alpha] = conformal_quantile(scores, alpha)
            for g, size in result.group_sizes.items():
                if size >= self.config.mondrian_min_group:
                    result.by_group[(alpha, g)] = conformal_quantile(scores[group == g], alpha)
        self._calibration = result
        return self

    def base_quantiles(self, rows: pd.DataFrame) -> FloatArray:
        """Rearranged LightGBM quantiles before the conformal correction."""
        return self._require_regressors().predict(rows)

    def calibration_scores(self, alpha: float) -> FloatArray:
        """Pooled calibration scores for ``alpha`` (used by ACI)."""
        return self._require_calibration().scores[alpha].copy()

    def corrections(self, rows: pd.DataFrame, alpha: float) -> FloatArray:
        """Conformal correction ``Q`` applied to each row for ``alpha``."""
        calibration = self._require_calibration()
        pooled = calibration.pooled[alpha]
        if not self.mondrian:
            return np.full(len(rows), pooled)
        group = rows[GROUP_COLUMN].to_numpy(dtype=np.int64)
        return np.array([calibration.by_group.get((alpha, int(g)), pooled) for g in group])

    def predict(self, rows: pd.DataFrame, quantiles: FloatArray | None = None) -> pd.DataFrame:
        """Final intervals. Pass ``quantiles`` from :meth:`base_quantiles` to skip re-predicting."""
        if quantiles is None:
            quantiles = self.base_quantiles(rows)
        corrections = {alpha: self.corrections(rows, alpha) for alpha in self.config.alphas}
        return self.assemble(rows, quantiles, corrections)

    def assemble(
        self,
        rows: pd.DataFrame,
        quantiles: FloatArray,
        corrections: dict[float, FloatArray],
    ) -> pd.DataFrame:
        """Turn base quantiles and per-row corrections into final intervals."""
        regressors = self._require_regressors()
        median = quantiles[:, regressors.column(0.5)]
        # Narrowest first (largest alpha), so each wider level can nest outside it.
        bounds: dict[float, tuple[FloatArray, FloatArray]] = {}
        inner_lower = median
        inner_upper = median
        for alpha in sorted(self.config.alphas, reverse=True):
            lower, upper = self._band(quantiles, alpha)
            q = corrections[alpha]
            lower = np.minimum(lower - q, inner_lower)
            upper = np.maximum(upper + q, inner_upper)
            bounds[alpha] = (lower, upper)
            inner_lower, inner_upper = lower, upper
        narrow_lower, narrow_upper = bounds[max(self.config.alphas)]
        point = np.clip(median, narrow_lower, narrow_upper)
        out: dict[str, FloatArray] = {"spread_bps": point}
        for alpha, level in zip(self.config.alphas, self.config.coverage_levels(), strict=True):
            out[f"lower_{level}"] = bounds[alpha][0]
            out[f"upper_{level}"] = bounds[alpha][1]
        # Project onto credit-spread support [0, inf); see project_spread_support.
        return project_spread_support(
            pd.DataFrame(out, index=rows.index), self.config.coverage_levels()
        )

    def group_corrections(self) -> dict[str, float]:
        """``Q`` values this model applies: pooled, plus per bucket if Mondrian."""
        calibration = self._require_calibration()
        out: dict[str, float] = {}
        for alpha, level in zip(self.config.alphas, self.config.coverage_levels(), strict=True):
            out[f"pooled_{level}"] = calibration.pooled[alpha]
            if not self.mondrian:
                continue
            for g in sorted(calibration.group_sizes):
                key = (alpha, g)
                if key in calibration.by_group:
                    out[f"bucket{g}_{level}"] = calibration.by_group[key]
        return out

    def _band(self, quantiles: FloatArray, alpha: float) -> tuple[FloatArray, FloatArray]:
        regressors = self._require_regressors()
        lower = quantiles[:, regressors.column(alpha / 2.0)]
        upper = quantiles[:, regressors.column(1.0 - alpha / 2.0)]
        return lower, upper

    def _require_regressors(self) -> QuantileRegressors:
        if self.regressors is None:
            raise RuntimeError("call fit before using the model")
        return self.regressors

    def _require_calibration(self) -> _Calibration:
        if self._calibration is None:
            raise RuntimeError("call fit or calibrate before predicting")
        return self._calibration


def _design(rows: pd.DataFrame) -> FloatArray:
    missing = [c for c in FEATURE_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    return rows[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
