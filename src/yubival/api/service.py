"""Value bonds described by static terms, using a loaded :class:`ModelArtifact`.

For each request row on date ``d``:

1. Point-in-time features from the stored trade tape (trades dated before
   ``d``) via :class:`FeatureEngine`. A ``bond_id`` known to the tape brings
   in that bond's own trades; otherwise the bond has no trade history.
2. Base LightGBM quantiles, then a conformal correction per level:
   - ``rolling-CQR``: ``Q`` from scores of labelled rows dated in
     ``[d - window, d)``, falling back to the static calibration scores
     below ``rolling_min_points``;
   - ``ACI`` (the default, ``config.default_calibration_method``): the same
     window at the ACI level ``alpha_t`` for ``d``.
3. Spreads map to clean prices on the latest risk-free curve published on
   or before ``d``. Settlement is ``d``. The accrual period comes from the
   regular coupon cycle that ends at maturity.

An interval end can be infinite (ACI at a very small ``alpha_t``, or too
few scores); callers receive it as ``inf`` and the API turns it into
``null``.
"""

from __future__ import annotations

import threading
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.features.point_in_time import QUERY_COLUMNS, FeatureEngine
from yubival.models.cqr import conformal_quantile
from yubival.models.price_mapping import price_intervals
from yubival.models.rolling import window_scores
from yubival.models.train import ModelArtifact
from yubival.pricing.schedule import add_months

FloatArray = NDArray[np.float64]
CalibrationMethod = Literal["rolling-CQR", "ACI"]
CALIBRATION_METHODS: tuple[str, ...] = ("rolling-CQR", "ACI")
REQUEST_COLUMNS: tuple[str, ...] = (*QUERY_COLUMNS, "day_count")


class Valuer:
    """Loaded once; thread-safe ``value`` calls share the feature cache."""

    def __init__(self, artifact: ModelArtifact) -> None:
        self.artifact = artifact
        self.config = artifact.config
        self.engine = FeatureEngine(artifact.bonds, artifact.trade_spreads, artifact.config)
        curve_dates = sorted(artifact.curves["date"])
        self._curve_dates: list[date] = curve_dates
        self._curve_ordinals = np.array([d.toordinal() for d in curve_dates], dtype=np.int64)
        self._lock = threading.Lock()

    @property
    def model_version(self) -> str:
        return self.artifact.model_version

    @property
    def default_method(self) -> CalibrationMethod:
        return "ACI" if self.config.default_calibration_method == "ACI" else "rolling-CQR"

    def value(
        self, requests: pd.DataFrame, method: CalibrationMethod | None = None
    ) -> pd.DataFrame:
        """One output row per request row, in request order.

        ``method=None`` uses ``config.default_calibration_method``.
        """
        if method is None:
            method = self.default_method
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"calibration_method must be one of {CALIBRATION_METHODS}")
        missing = [c for c in REQUEST_COLUMNS if c not in requests.columns]
        if missing:
            raise ValueError(f"request is missing columns: {missing}")
        if len(requests) == 0:
            raise ValueError("no bonds to value")
        requests = requests.reset_index(drop=True)
        coupon = requests["coupon"].to_numpy(dtype=np.float64)
        if not bool(np.isfinite(coupon).all()) or bool((coupon < 0.0).any()):
            raise ValueError("coupon must be finite and non-negative")
        curve_dates = [self._curve_date(d) for d in requests["as_of"]]
        with self._lock:
            features = self.engine.query(requests)
        model = self.artifact.model
        quantiles = model.base_quantiles(features)
        corrections = {
            alpha: self._corrections(features["as_of"], alpha, method)
            for alpha in self.config.alphas
        }
        spreads = model.assemble(features, quantiles, corrections)
        prices = self._prices(requests, features, spreads, curve_dates)

        labels = self.config.liquidity_bucket_labels
        out = pd.DataFrame(
            {
                "as_of": requests["as_of"],
                "point_spread_bps": spreads["spread_bps"],
                "point_price": prices["price_point"],
            }
        )
        for level in self.config.coverage_levels():
            out[f"spread_lower_{level}"] = spreads[f"lower_{level}"]
            out[f"spread_upper_{level}"] = spreads[f"upper_{level}"]
            out[f"price_lower_{level}"] = prices[f"price_lower_{level}"]
            out[f"price_upper_{level}"] = prices[f"price_upper_{level}"]
        out["liquidity_bucket"] = [labels[int(b)] for b in features["liquidity_bucket"]]
        out["n_comparables"] = features["n_comparables"].to_numpy(dtype=np.int64)
        out["n_trades_90d"] = features["n_trades_90d"].to_numpy(dtype=np.int64)
        out["curve_date"] = curve_dates
        out["calibration_method"] = method
        out["model_version"] = self.model_version
        return out

    def _corrections(self, as_of: pd.Series, alpha: float, method: str) -> FloatArray:
        days = list(as_of)
        out = np.empty(len(days))
        by_day: dict[date, float] = {}
        for i, day in enumerate(days):
            q = by_day.get(day)
            if q is None:
                pool = window_scores(self.artifact.history, alpha, day, self.config)
                if method == "rolling-CQR":
                    level = alpha
                else:
                    level = max(
                        self.config.aci_alpha_min,
                        self.artifact.aci_alpha(alpha, day) - self.config.aci_alpha_slack,
                    )
                q = conformal_quantile(pool, level)
                by_day[day] = q
            out[i] = q
        return out

    def _curve_date(self, day: object) -> date:
        if not isinstance(day, date):
            raise TypeError("as_of must be a date")
        k = int(np.searchsorted(self._curve_ordinals, day.toordinal(), side="right")) - 1
        if k < 0:
            raise ValueError(
                f"as_of {day} is before the first published risk-free curve "
                f"({self._curve_dates[0]})"
            )
        return self._curve_dates[k]

    def _prices(
        self,
        requests: pd.DataFrame,
        features: pd.DataFrame,
        spreads: pd.DataFrame,
        curve_dates: list[date],
    ) -> pd.DataFrame:
        ids = [f"req-{i}" for i in range(len(requests))]
        maturities = list(requests["maturity_date"])
        frequencies = [int(f) for f in requests["frequency"]]
        dated = [
            regular_accrual_start(m, f, d)
            for m, f, d in zip(maturities, frequencies, requests["as_of"], strict=True)
        ]
        bonds = pd.DataFrame(
            {
                "bond_id": ids,
                "coupon": requests["coupon"].to_numpy(dtype=np.float64),
                "issue_date": dated,
                "maturity_date": maturities,
                "frequency": frequencies,
                "day_count": [str(v) for v in requests["day_count"]],
                "face": self.config.face,
            }
        )
        rows = pd.DataFrame(
            {
                "bond_id": ids,
                "as_of": list(requests["as_of"]),
                "tenor_years": features["tenor_years"].to_numpy(dtype=np.float64),
            }
        )
        return price_intervals(
            rows, spreads, bonds, self.artifact.curves, self.config, curve_dates=curve_dates
        )


def regular_accrual_start(maturity: date, frequency: int, as_of: date) -> date:
    """Latest date on the regular coupon cycle ending at ``maturity`` that is <= ``as_of``.

    Accrued interest depends only on the current coupon period, so this is
    a valid dated date when the true issue date is not supplied.
    """
    if frequency not in (1, 2, 4):
        raise ValueError("frequency must be 1, 2, or 4")
    if maturity <= as_of:
        raise ValueError("maturity_date must be after as_of")
    # Step one period at a time, exactly as coupon_schedule does: month-end
    # clamping makes the cycle path-dependent, so a direct jump can leave it.
    step = 12 // frequency
    cursor = maturity
    while cursor > as_of:
        cursor = add_months(cursor, -step)
    return cursor
