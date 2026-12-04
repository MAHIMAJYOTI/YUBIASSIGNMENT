"""Fit every model once and score it on the out-of-sample slices.

Models:

- ``baseline``: matrix pricing (rating x tenor medians, empirical intervals).
- ``cqr``: LightGBM quantiles plus pooled conformal correction.
- ``mondrian_cqr``: the same base quantiles, with the correction computed per
  liquidity bucket.
- ``rolling_cqr``: pooled base band, correction from the last
  ``rolling_window_days`` of labels.
- ``rolling_cqr_aci``: the default method. ACI on rolling scores; the alpha
  path is learned online over the time test set (each date uses only earlier
  outcomes) and replayed on issuer-held-out rows of the same dates.

The window and ACI step come from :mod:`yubival.models.tuning`, which only
sees a separate development market (seed 43).

All fitting uses ``train`` (trades before ``train_end`` for the baseline);
all conformal calibration uses ``calibration``. ``test`` and
``issuer_holdout`` are only predicted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from yubival.config import Config
from yubival.data.generator import MarketData
from yubival.eval.metrics import coverage_by, summarize
from yubival.features.dataset import DatasetSplits, build_dataset
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.aci import (
    ACIResult,
    AdaptiveRollingCQR,
    aci_predictions,
    extended_alpha_path,
    run_aci,
)
from yubival.models.cqr import CQRModel, QuantileRegressors
from yubival.models.matrix_baseline import MatrixBaseline
from yubival.models.price_mapping import price_intervals
from yubival.models.rolling import RollingCQR

MODEL_NAMES: tuple[str, ...] = (
    "baseline",
    "cqr",
    "mondrian_cqr",
    "rolling_cqr",
    "rolling_cqr_aci",
)
DEFAULT_MODEL = "rolling_cqr_aci"
SLICE_NAMES: tuple[str, ...] = ("test", "issuer_holdout")
PERIODS: tuple[str, ...] = ("pre", "post_transition", "post_adapted", "post_all")


def label_history(splits: DatasetSplits) -> pd.DataFrame:
    """Labelled rows rolling calibration may use: calibration plus time-test rows.

    Issuer-held-out rows are excluded, so held-out issuers' own labels are
    never learned from. :class:`RollingCQR` only reads rows dated strictly
    before each valuation date.
    """
    return pd.concat([splits.calibration, splits.test], ignore_index=True)


def period_masks(rows: pd.DataFrame, shock_date: date, config: Config) -> dict[str, np.ndarray]:
    """Pre-shock; transition (first ``regime_transition_days``); adapted; all post."""
    as_of = np.array([d.toordinal() for d in rows["as_of"]], dtype=np.int64)
    shock = shock_date.toordinal()
    adapted = (shock_date + timedelta(days=config.regime_transition_days)).toordinal()
    return {
        "pre": as_of < shock,
        "post_transition": (as_of >= shock) & (as_of < adapted),
        "post_adapted": as_of >= adapted,
        "post_all": as_of >= shock,
    }


def shock_day_mask(rows: pd.DataFrame, shock_date: date) -> np.ndarray:
    """Rows on the first valuation date on or after the shock.

    Every label available on that date predates the shock, so no causal
    calibration can know about the jump yet.
    """
    as_of = rows["as_of"]
    after = as_of[as_of >= shock_date]
    if after.empty:
        return np.zeros(len(rows), dtype=bool)
    return np.asarray(as_of == after.min(), dtype=bool)


@dataclass(frozen=True)
class Evaluation:
    """Everything the report and plots need."""

    splits: DatasetSplits
    predictions: dict[str, dict[str, pd.DataFrame]]
    metrics: pd.DataFrame
    by_rating: pd.DataFrame
    by_liquidity: pd.DataFrame
    regime: pd.DataFrame
    aci: dict[float, ACIResult]
    aci_static: dict[float, ACIResult]
    corrections: dict[str, dict[str, float]]
    price_check: dict[str, float]


def evaluate(
    market: MarketData,
    config: Config,
    *,
    splits: DatasetSplits | None = None,
    regressors: QuantileRegressors | None = None,
) -> Evaluation:
    """Fit (or reuse) every model and score the test slices.

    Pass ``splits`` and fitted ``regressors`` to reuse work already done by
    the training step. Base quantiles are predicted once per slice and shared
    by all CQR variants, which use the same base model.
    """
    if splits is None:
        splits = build_dataset(market, config)
    if regressors is None:
        regressors = QuantileRegressors(config).fit(splits.train)
    slices = {"test": splits.test, "issuer_holdout": splits.issuer_holdout}
    quantiles = {name: regressors.predict(rows) for name, rows in slices.items()}
    cal_quantiles = regressors.predict(splits.calibration)

    baseline = MatrixBaseline(config).fit(splits.train_trades).calibrate(splits.calibration)
    cqr = CQRModel(config, regressors=regressors).calibrate(splits.calibration, cal_quantiles)
    mondrian = CQRModel(config, mondrian=True, regressors=regressors).calibrate(
        splits.calibration, cal_quantiles
    )
    rolling = RollingCQR(cqr, label_history(splits), np.vstack([cal_quantiles, quantiles["test"]]))
    test_q = quantiles["test"]
    default_test, aci = aci_predictions(
        cqr, splits.test, config, history=rolling.history, quantiles=test_q
    )
    adaptive = AdaptiveRollingCQR(
        cqr,
        rolling.history,
        aci[config.alphas[0]].date_ordinals,
        {alpha: extended_alpha_path(result, alpha, config) for alpha, result in aci.items()},
    )
    predictions: dict[str, dict[str, pd.DataFrame]] = {
        "baseline": {name: baseline.predict(rows) for name, rows in slices.items()},
    }
    for model_name, model in (("cqr", cqr), ("mondrian_cqr", mondrian), ("rolling_cqr", rolling)):
        predictions[model_name] = {
            name: model.predict(rows, quantiles[name]) for name, rows in slices.items()
        }
    predictions[DEFAULT_MODEL] = {
        "test": default_test,
        "issuer_holdout": adaptive.predict(splits.issuer_holdout, quantiles["issuer_holdout"]),
    }

    metric_rows: list[dict[str, object]] = []
    rating_rows: list[pd.DataFrame] = []
    liquidity_rows: list[pd.DataFrame] = []
    level = 90
    for slice_name, rows in slices.items():
        y = rows[LABEL_COLUMN].to_numpy(dtype=np.float64)
        for model_name in MODEL_NAMES:
            pred = predictions[model_name][slice_name]
            metric_rows.append(
                {"slice": slice_name, "model": model_name, **summarize(y, pred, config)}
            )
            for frame, column, sink in (
                (rows, "rating", rating_rows),
                (rows, "liquidity_bucket", liquidity_rows),
            ):
                table = coverage_by(y, pred, frame[column], level).reset_index()
                table.insert(0, "model", model_name)
                table.insert(0, "slice", slice_name)
                sink.append(table)

    aci_static = {
        alpha: run_aci(cqr, splits.test, alpha, config, quantiles=test_q) for alpha in config.alphas
    }
    regime = _regime_table(
        splits.test,
        predictions["cqr"]["test"],
        predictions["rolling_cqr"]["test"],
        default_test,
        aci_static,
        splits.shock_date,
        config,
    )

    by_liquidity = pd.concat(liquidity_rows, ignore_index=True)
    labels = dict(enumerate(config.liquidity_bucket_labels))
    by_liquidity["group"] = by_liquidity["group"].map(lambda g: labels.get(int(g), str(g)))

    return Evaluation(
        splits=splits,
        predictions=predictions,
        metrics=pd.DataFrame(metric_rows),
        by_rating=pd.concat(rating_rows, ignore_index=True),
        by_liquidity=by_liquidity,
        regime=regime,
        aci=aci,
        aci_static=aci_static,
        corrections={
            "cqr": cqr.group_corrections(),
            "mondrian_cqr": mondrian.group_corrections(),
        },
        price_check=_price_check(market, splits.test, predictions[DEFAULT_MODEL]["test"], config),
    )


def _regime_table(
    test: pd.DataFrame,
    static: pd.DataFrame,
    rolling: pd.DataFrame,
    default: pd.DataFrame,
    aci_static: dict[float, ACIResult],
    shock_date: date,
    config: Config,
) -> pd.DataFrame:
    y = test[LABEL_COLUMN].to_numpy(dtype=np.float64)
    masks = period_masks(test, shock_date, config)
    rows: list[dict[str, object]] = []
    for alpha, level in zip(config.alphas, config.coverage_levels(), strict=True):
        intervals = {
            "static_cqr": (
                static[f"lower_{level}"].to_numpy(),
                static[f"upper_{level}"].to_numpy(),
            ),
            "rolling_cqr": (
                rolling[f"lower_{level}"].to_numpy(),
                rolling[f"upper_{level}"].to_numpy(),
            ),
            "aci_rolling": (
                default[f"lower_{level}"].to_numpy(),
                default[f"upper_{level}"].to_numpy(),
            ),
            "aci_static_scores": (aci_static[alpha].lower, aci_static[alpha].upper),
        }
        for period in PERIODS:
            mask = masks[period]
            if not bool(mask.any()):
                continue
            row: dict[str, object] = {"level": level, "period": period, "n": int(mask.sum())}
            for name, (lower, upper) in intervals.items():
                covered = (y >= lower) & (y <= upper)
                row[f"{name}_cov"] = float(covered[mask].mean())
            for name, (lower, upper) in intervals.items():
                row[f"{name}_width"] = float((upper - lower)[mask].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _price_check(
    market: MarketData, rows: pd.DataFrame, spreads: pd.DataFrame, config: Config
) -> dict[str, float]:
    """Price-space coverage for one model; should equal spread-space coverage."""
    prices = price_intervals(rows, spreads, market.bonds, market.curves, config)
    truth = pd.DataFrame(
        {"spread_bps": rows[LABEL_COLUMN].to_numpy(dtype=np.float64)}, index=rows.index
    )
    for level in config.coverage_levels():
        truth[f"lower_{level}"] = truth["spread_bps"]
        truth[f"upper_{level}"] = truth["spread_bps"]
    true_price = price_intervals(rows, truth, market.bonds, market.curves, config)["price_point"]
    out: dict[str, float] = {}
    y = rows[LABEL_COLUMN].to_numpy(dtype=np.float64)
    for level in config.coverage_levels():
        lo = prices[f"price_lower_{level}"].to_numpy()
        hi = prices[f"price_upper_{level}"].to_numpy()
        tp = true_price.to_numpy()
        out[f"price_coverage_{level}"] = float(np.mean((tp >= lo) & (tp <= hi)))
        s_lo = spreads[f"lower_{level}"].to_numpy()
        s_hi = spreads[f"upper_{level}"].to_numpy()
        out[f"spread_coverage_{level}"] = float(np.mean((y >= s_lo) & (y <= s_hi)))
        out[f"price_width_{level}"] = float(np.mean(hi - lo))
    out["price_mae"] = float(
        np.mean(np.abs(prices["price_point"].to_numpy() - true_price.to_numpy()))
    )
    return out
