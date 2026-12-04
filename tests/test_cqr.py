"""CQR, Mondrian CQR and ACI: interval invariants and coverage."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from yubival.eval.evaluate import period_masks, shock_day_mask
from yubival.eval.metrics import binomial_floor
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.aci import run_aci
from yubival.models.cqr import (
    CQRModel,
    QuantileRegressors,
    conformal_quantile,
    conformity_scores,
)

from market_cache import (
    medium_config,
    medium_default,
    medium_models,
    medium_splits,
    small_config,
    small_splits,
)

LEVELS = medium_config().coverage_levels()
ALPHAS = medium_config().alphas


def _covered(y: np.ndarray, pred: pd.DataFrame, level: int) -> np.ndarray:
    return (y >= pred[f"lower_{level}"].to_numpy()) & (y <= pred[f"upper_{level}"].to_numpy())


def _assert_valid_intervals(pred: pd.DataFrame) -> None:
    assert np.isfinite(pred["spread_bps"].to_numpy()).all()
    point = pred["spread_bps"].to_numpy()
    for level in LEVELS:
        assert (pred[f"lower_{level}"].to_numpy() <= point).all()
        assert (point <= pred[f"upper_{level}"].to_numpy()).all()
    for narrow, wide in itertools.pairwise(LEVELS):
        assert (pred[f"lower_{wide}"].to_numpy() <= pred[f"lower_{narrow}"].to_numpy()).all()
        assert (pred[f"upper_{narrow}"].to_numpy() <= pred[f"upper_{wide}"].to_numpy()).all()


def test_conformal_quantile_hand_cases() -> None:
    scores = np.arange(1.0, 11.0)
    # n = 10, alpha = 0.2: k = ceil(11 * 0.8) = 9 -> the 9th smallest score.
    assert conformal_quantile(scores, 0.2) == 9.0
    # alpha = 0.1: k = ceil(11 * 0.9) = 10.
    assert conformal_quantile(scores, 0.1) == 10.0
    # alpha = 0.05: k = ceil(10.45) = 11 > n, so the interval is unbounded.
    assert math.isinf(conformal_quantile(scores, 0.05))
    assert math.isinf(conformal_quantile(np.array([]), 0.1))


def test_conformity_score_sign() -> None:
    lower = np.array([0.0, 0.0, 0.0])
    upper = np.array([10.0, 10.0, 10.0])
    y = np.array([4.0, -3.0, 12.0])
    # Inside: max(0 - 4, 4 - 10) = -4. Below: 3. Above: 2.
    np.testing.assert_array_equal(conformity_scores(lower, upper, y), [-4.0, 3.0, 2.0])


def test_every_model_returns_valid_nested_intervals() -> None:
    splits = medium_splits()
    for model in medium_models():
        for rows in (splits.test, splits.issuer_holdout, splits.calibration):
            _assert_valid_intervals(model.predict(rows))


def test_base_quantiles_never_cross() -> None:
    _, pooled, _ = medium_models()
    quantiles = pooled.base_quantiles(medium_splits().test)
    assert (np.diff(quantiles, axis=1) >= 0.0).all()
    assert pooled.regressors is not None
    assert list(pooled.regressors.levels) == sorted(pooled.regressors.levels)


def test_pooled_and_mondrian_share_the_base_model() -> None:
    _, pooled, mondrian = medium_models()
    rows = medium_splits().test
    np.testing.assert_array_equal(pooled.base_quantiles(rows), mondrian.base_quantiles(rows))


def test_pooled_cqr_coverage_on_exchangeable_rows() -> None:
    """A random row split of the calibration window is exchangeable by construction."""
    config = medium_config()
    _, pooled, _ = medium_models()
    cal = medium_splits().calibration
    rng = np.random.default_rng(config.seed)
    first = rng.random(len(cal)) < 0.5
    model = CQRModel(config, regressors=pooled.regressors).calibrate(cal[first])
    held = cal[~first]
    y = held[LABEL_COLUMN].to_numpy()
    pred = model.predict(held)
    for level in LEVELS:
        coverage = float(_covered(y, pred, level).mean())
        floor = binomial_floor(level / 100, len(held), config.coverage_tolerance_sigma)
        assert coverage >= floor, (level, coverage, floor)


def test_static_cqr_under_covers_post_shock_while_default_holds() -> None:
    """After the shock, static CQR falls below the floor and the default method does not.

    The default method is checked on post-shock rows after the shock day:
    on the shock day itself every available label predates the jump, so no
    conformal method can anticipate it (the full-period numbers, shock day
    included, are reported in reports/report.md).
    """
    config = medium_config()
    _, pooled, _ = medium_models()
    splits = medium_splits()
    test = splits.test
    y = test[LABEL_COLUMN].to_numpy()
    post = period_masks(test, splits.shock_date, config)["post_all"]
    after_shock_day = post & ~shock_day_mask(test, splits.shock_date)
    assert after_shock_day.sum() > 500
    static = pooled.predict(test)
    default = medium_default()
    for level in LEVELS:
        static_cov = float(_covered(y, static, level)[post].mean())
        static_floor = binomial_floor(level / 100, int(post.sum()), config.coverage_tolerance_sigma)
        assert static_cov < static_floor, (level, static_cov, static_floor)
        default_cov = float(_covered(y, default, level)[after_shock_day].mean())
        floor = binomial_floor(
            level / 100, int(after_shock_day.sum()), config.coverage_tolerance_sigma
        )
        assert default_cov >= floor, (level, default_cov, floor)


def test_mondrian_least_liquid_bucket_is_wider() -> None:
    _, _, mondrian = medium_models()
    test = medium_splits().test
    pred = mondrian.predict(test)
    bucket = test["liquidity_bucket"].to_numpy()
    least, most = int(bucket.min()), int(bucket.max())
    assert least != most
    for level in LEVELS:
        width = (pred[f"upper_{level}"] - pred[f"lower_{level}"]).to_numpy()
        assert np.median(width[bucket == least]) > np.median(width[bucket == most])


def test_small_mondrian_bucket_falls_back_to_pooled() -> None:
    config = medium_config()
    _, pooled, _ = medium_models()
    cal = medium_splits().calibration
    liquid = cal[cal["liquidity_bucket"] == 2]
    others = cal[cal["liquidity_bucket"] != 2]
    tiny = pd.concat([others, liquid.iloc[: config.mondrian_min_group - 1]])
    model = CQRModel(config, mondrian=True, regressors=pooled.regressors).calibrate(tiny)
    rows = liquid.iloc[:5]
    for alpha in ALPHAS:
        expected = model.corrections(rows.iloc[:1].assign(liquidity_bucket=-1), alpha)[0]
        np.testing.assert_array_equal(model.corrections(rows, alpha), expected)


def test_aci_post_shock_coverage_is_closer_to_target() -> None:
    config = medium_config()
    _, pooled, _ = medium_models()
    test = medium_splits().test
    y = test[LABEL_COLUMN].to_numpy()
    post = (test["regime"] == "post").to_numpy()
    assert post.sum() > 500
    static = pooled.predict(test)
    for alpha, level in zip(ALPHAS, LEVELS, strict=True):
        result = run_aci(pooled, test, alpha, config)
        target = 1.0 - alpha
        static_gap = abs(float(_covered(y, static, level)[post].mean()) - target)
        aci_gap = abs(float(result.covered[post].mean()) - target)
        assert aci_gap < static_gap, (level, aci_gap, static_gap)


def test_aci_alpha_path_follows_the_update_rule() -> None:
    config = medium_config()
    _, pooled, _ = medium_models()
    test = medium_splits().test
    alpha = 0.10
    result = run_aci(pooled, test, alpha, config)
    assert result.alpha_path[0] == alpha
    expected = np.clip(
        result.alpha_path[:-1] + config.aci_gamma * (alpha - result.date_miscoverage[:-1]),
        config.aci_alpha_min,
        config.aci_alpha_max,
    )
    np.testing.assert_allclose(result.alpha_path[1:], expected, rtol=0, atol=1e-15)
    assert (result.lower <= result.upper).all()


def test_predict_before_fit_raises() -> None:
    model = CQRModel(small_config())
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(small_splits().test)


def test_determinism() -> None:
    config = small_config()
    splits = small_splits()
    first = CQRModel(config, mondrian=True).fit(splits.train, splits.calibration)
    second = CQRModel(config, mondrian=True).fit(splits.train, splits.calibration)
    a = first.predict(splits.test).to_numpy()
    b = second.predict(splits.test).to_numpy()
    assert a.tobytes() == b.tobytes()
    raw = QuantileRegressors(config).fit(splits.train).predict(splits.test)
    assert raw.tobytes() == first.base_quantiles(splits.test).tobytes()
