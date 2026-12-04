"""Out-of-sample check on a market regenerated with a different seed.

The LightGBM quantile models are frozen: trained on the seed-2024 medium
market and never refitted. They are applied to a market drawn with seed
777: new issuers, issuer effects, liquidity, trade tape, risk-free path and
common factor. Conformal calibration then uses that market's own labels:
- the static model, calibrated on the new market's calibration split;
- rolling CQR, from labels dated strictly before each valuation date;
- the default method, ACI on those rolling scores.

Calibrating is part of the pipeline, not refitting. If the pipeline had
memorised seed-2024 data, coverage would collapse here. Targets and the
3-sigma tolerance are the same as everywhere else.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from functools import lru_cache

import numpy as np

from yubival.config import Config
from yubival.data.generator import generate
from yubival.eval.evaluate import label_history, period_masks, shock_day_mask
from yubival.eval.metrics import binomial_floor
from yubival.features.dataset import DatasetSplits, build_dataset
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.aci import aci_predictions
from yubival.models.cqr import CQRModel
from yubival.models.rolling import RollingCQR, score_history

from market_cache import medium_config, medium_models, medium_splits

OTHER_SEED = 777


def other_config() -> Config:
    return replace(medium_config(), seed=OTHER_SEED)


@lru_cache(maxsize=1)
def other_splits() -> DatasetSplits:
    config = other_config()
    return build_dataset(generate(config), config)


def _assert_coverage(covered: np.ndarray, level: int, label: str) -> None:
    floor = binomial_floor(level / 100, len(covered), medium_config().coverage_tolerance_sigma)
    coverage = float(covered.mean())
    assert coverage >= floor, (label, level, len(covered), coverage, floor)


def test_new_seed_really_is_a_different_market() -> None:
    a, b = medium_splits(), other_splits()
    assert a.train_end == b.train_end
    ya = a.test[LABEL_COLUMN].to_numpy()[:1000]
    yb = b.test[LABEL_COLUMN].to_numpy()[:1000]
    assert not np.allclose(ya, yb)


def test_frozen_model_keeps_coverage_on_new_seed() -> None:
    _, pooled, _ = medium_models()
    splits = other_splits()
    config = other_config()
    model = CQRModel(config, regressors=pooled.regressors).calibrate(splits.calibration)
    rolling = RollingCQR(model, label_history(splits))
    test = splits.test
    y = test[LABEL_COLUMN].to_numpy()
    masks = period_masks(test, splits.shock_date, config)
    quantiles = model.base_quantiles(test)
    rolling_pred = rolling.predict(test, quantiles)
    for level in config.coverage_levels():
        lo = rolling_pred[f"lower_{level}"].to_numpy()
        hi = rolling_pred[f"upper_{level}"].to_numpy()
        covered = (y >= lo) & (y <= hi)
        _assert_coverage(covered[masks["pre"]], level, "rolling pre-shock")
        _assert_coverage(covered[masks["post_adapted"]], level, "rolling post-adapted")


def test_default_method_on_new_seed() -> None:
    """ACI on rolling scores: floors outside the shock day, and recovery within one window."""
    _, pooled, _ = medium_models()
    splits = other_splits()
    config = other_config()
    model = CQRModel(config, regressors=pooled.regressors).calibrate(splits.calibration)
    history = score_history(model, label_history(splits))
    test = splits.test
    pred, _ = aci_predictions(model, test, config, history=history)
    y = test[LABEL_COLUMN].to_numpy()
    outside_shock_day = ~shock_day_mask(test, splits.shock_date)
    recovered_from = splits.shock_date + timedelta(days=config.rolling_window_days)
    recovered = (test["as_of"] >= recovered_from).to_numpy()
    for level in config.coverage_levels():
        lo = pred[f"lower_{level}"].to_numpy()
        hi = pred[f"upper_{level}"].to_numpy()
        covered = (y >= lo) & (y <= hi)
        _assert_coverage(covered[outside_shock_day], level, "default outside shock day")
        _assert_coverage(covered[recovered], level, "default after one window")


def test_frozen_model_coverage_on_new_seed_issuer_holdout_pre_shock() -> None:
    """Unseen issuers of an unseen market, before the shock."""
    _, pooled, _ = medium_models()
    splits = other_splits()
    config = other_config()
    model = CQRModel(config, regressors=pooled.regressors).calibrate(splits.calibration)
    rolling = RollingCQR(model, label_history(splits))
    rows = splits.issuer_holdout
    pre = period_masks(rows, splits.shock_date, config)["pre"]
    assert pre.sum() > 200
    y = rows[LABEL_COLUMN].to_numpy()
    pred = rolling.predict(rows)
    for level in config.coverage_levels():
        lo = pred[f"lower_{level}"].to_numpy()
        hi = pred[f"upper_{level}"].to_numpy()
        _assert_coverage(((y >= lo) & (y <= hi))[pre], level, "holdout pre-shock")
