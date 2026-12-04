"""Rolling (time-local) CQR and ACI on rolling scores."""

from __future__ import annotations

import itertools
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from yubival.config import Config
from yubival.eval.evaluate import label_history, period_masks, shock_day_mask
from yubival.eval.metrics import binomial_floor
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.aci import (
    AdaptiveRollingCQR,
    aci_predictions,
    extended_alpha_path,
    run_aci,
)
from yubival.models.rolling import RollingCQR, ScoreHistory, score_history, window_scores

from market_cache import (
    medium_config,
    medium_default,
    medium_models,
    medium_rolling,
    medium_splits,
)

LEVELS = medium_config().coverage_levels()
ALPHAS = medium_config().alphas


def _covered(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return (y >= lower) & (y <= upper)


def _assert_coverage(covered: np.ndarray, level: int) -> None:
    """One-sided check: coverage must not fall below nominal - 3 sigma."""
    config = medium_config()
    coverage = float(covered.mean())
    floor = binomial_floor(level / 100, len(covered), config.coverage_tolerance_sigma)
    assert coverage >= floor, (level, len(covered), coverage, floor)


def _masks() -> dict[str, np.ndarray]:
    splits = medium_splits()
    return period_masks(splits.test, splits.shock_date, medium_config())


def test_rolling_cqr_returns_valid_nested_intervals() -> None:
    splits = medium_splits()
    rolling = medium_rolling()
    for rows in (splits.test, splits.issuer_holdout):
        pred = rolling.predict(rows)
        point = pred["spread_bps"].to_numpy()
        assert np.isfinite(point).all()
        for level in LEVELS:
            assert (pred[f"lower_{level}"].to_numpy() <= point).all()
            assert (point <= pred[f"upper_{level}"].to_numpy()).all()
        for narrow, wide in itertools.pairwise(LEVELS):
            assert (pred[f"lower_{wide}"].to_numpy() <= pred[f"lower_{narrow}"].to_numpy()).all()
            assert (pred[f"upper_{narrow}"].to_numpy() <= pred[f"upper_{wide}"].to_numpy()).all()


def test_rolling_cqr_coverage_pre_shock() -> None:
    test = medium_splits().test
    pre = _masks()["pre"]
    assert pre.sum() > 500
    y = test[LABEL_COLUMN].to_numpy()
    pred = medium_rolling().predict(test)
    for level in LEVELS:
        lower = pred[f"lower_{level}"].to_numpy()
        upper = pred[f"upper_{level}"].to_numpy()
        _assert_coverage(_covered(y, lower, upper)[pre], level)


def test_rolling_cqr_coverage_post_shock() -> None:
    """Once the window holds only post-shock labels, coverage is back within tolerance."""
    test = medium_splits().test
    adapted = _masks()["post_adapted"]
    assert adapted.sum() > 500
    y = test[LABEL_COLUMN].to_numpy()
    pred = medium_rolling().predict(test)
    for level in LEVELS:
        lower = pred[f"lower_{level}"].to_numpy()
        upper = pred[f"upper_{level}"].to_numpy()
        _assert_coverage(_covered(y, lower, upper)[adapted], level)


def test_aci_on_rolling_scores_coverage_post_shock() -> None:
    config = medium_config()
    _, pooled, _ = medium_models()
    test = medium_splits().test
    adapted = _masks()["post_adapted"]
    y = test[LABEL_COLUMN].to_numpy()
    history = medium_rolling().history
    for alpha, level in zip(ALPHAS, LEVELS, strict=True):
        result = run_aci(pooled, test, alpha, config, history=history)
        _assert_coverage(_covered(y, result.lower, result.upper)[adapted], level)


def test_default_method_is_aci_on_rolling_scores() -> None:
    assert Config().default_calibration_method == "ACI"
    assert medium_config().default_calibration_method == "ACI"


def test_default_method_returns_valid_nested_intervals() -> None:
    pred = medium_default()
    point = pred["spread_bps"].to_numpy()
    for level in LEVELS:
        assert (pred[f"lower_{level}"].to_numpy() <= point).all()
        assert (point <= pred[f"upper_{level}"].to_numpy()).all()
    for narrow, wide in itertools.pairwise(LEVELS):
        assert (pred[f"lower_{wide}"].to_numpy() <= pred[f"lower_{narrow}"].to_numpy()).all()
        assert (pred[f"upper_{narrow}"].to_numpy() <= pred[f"upper_{wide}"].to_numpy()).all()


def test_default_method_meets_floor_on_full_time_test() -> None:
    """The default method meets every 3-sigma floor on the whole time test set."""
    test = medium_splits().test
    y = test[LABEL_COLUMN].to_numpy()
    pred = medium_default()
    for level in LEVELS:
        lower = pred[f"lower_{level}"].to_numpy()
        upper = pred[f"upper_{level}"].to_numpy()
        _assert_coverage(_covered(y, lower, upper), level)


def test_default_method_meets_floor_outside_the_shock_day() -> None:
    """Every test date except the first one after the unannounced shock."""
    splits = medium_splits()
    test = splits.test
    keep = ~shock_day_mask(test, splits.shock_date)
    assert 0 < (~keep).sum() < len(test)
    y = test[LABEL_COLUMN].to_numpy()
    pred = medium_default()
    for level in LEVELS:
        lower = pred[f"lower_{level}"].to_numpy()
        upper = pred[f"upper_{level}"].to_numpy()
        _assert_coverage(_covered(y, lower, upper)[keep], level)


def test_default_method_recovers_within_one_window_of_the_shock() -> None:
    """From ``rolling_window_days`` after the shock, coverage is back above the floor."""
    config = medium_config()
    splits = medium_splits()
    test = splits.test
    recovered_from = splits.shock_date + timedelta(days=config.rolling_window_days)
    recovered = (test["as_of"] >= recovered_from).to_numpy()
    assert recovered.sum() > 500
    y = test[LABEL_COLUMN].to_numpy()
    pred = medium_default()
    for level in LEVELS:
        lower = pred[f"lower_{level}"].to_numpy()
        upper = pred[f"upper_{level}"].to_numpy()
        _assert_coverage(_covered(y, lower, upper)[recovered], level)


def test_replayed_alpha_path_matches_the_online_run() -> None:
    """AdaptiveRollingCQR (used for held-out issuers and the API) equals online ACI."""
    config = medium_config()
    _, pooled, _ = medium_models()
    test = medium_splits().test
    history = medium_rolling().history
    pred, results = aci_predictions(pooled, test, config, history=history)
    replay = AdaptiveRollingCQR(
        pooled,
        history,
        results[config.alphas[0]].date_ordinals,
        {a: extended_alpha_path(r, a, config) for a, r in results.items()},
    )
    pd.testing.assert_frame_equal(replay.predict(test), pred)


def test_rolling_beats_static_after_shock() -> None:
    """The comparison the report makes: static CQR under-covers after the shock."""
    _, pooled, _ = medium_models()
    test = medium_splits().test
    post = _masks()["post_all"]
    y = test[LABEL_COLUMN].to_numpy()
    static = pooled.predict(test)
    rolling = medium_rolling().predict(test)
    for level in LEVELS:
        cols = (f"lower_{level}", f"upper_{level}")
        static_cov = _covered(y, *(static[c].to_numpy() for c in cols))[post].mean()
        rolling_cov = _covered(y, *(rolling[c].to_numpy() for c in cols))[post].mean()
        assert rolling_cov > static_cov, (level, rolling_cov, static_cov)


def _poison_from(frame: pd.DataFrame, cutoff: object) -> pd.DataFrame:
    """Replace every label dated on or after ``cutoff`` with a wild value."""
    out = frame.copy()
    late = (out["as_of"] >= cutoff).to_numpy()
    out.loc[late, LABEL_COLUMN] = out.loc[late, LABEL_COLUMN] + 5000.0
    return out


def test_rolling_cqr_has_no_lookahead() -> None:
    """Changing labels dated on or after day d must not change predictions for d."""
    _, pooled, _ = medium_models()
    splits = medium_splits()
    dates = sorted(set(splits.test["as_of"]))
    day = dates[len(dates) // 2]
    rows = splits.test[splits.test["as_of"] == day]
    clean = RollingCQR(pooled, label_history(splits)).predict(rows)
    poisoned_history = pd.concat(
        [splits.calibration, _poison_from(splits.test, day)], ignore_index=True
    )
    poisoned = RollingCQR(pooled, poisoned_history).predict(rows)
    pd.testing.assert_frame_equal(clean, poisoned)


def test_aci_has_no_lookahead() -> None:
    """ACI intervals up to and including day d ignore every label dated on or after d."""
    config = medium_config()
    _, pooled, _ = medium_models()
    splits = medium_splits()
    dates = sorted(set(splits.test["as_of"]))
    day = dates[len(dates) // 2]
    poisoned_test = _poison_from(splits.test, day)
    poisoned_history = score_history(
        pooled, pd.concat([splits.calibration, poisoned_test], ignore_index=True)
    )
    alpha = 0.10
    clean = run_aci(pooled, splits.test, alpha, config, history=medium_rolling().history)
    poisoned = run_aci(pooled, poisoned_test, alpha, config, history=poisoned_history)
    upto = (splits.test["as_of"] <= day).to_numpy()
    np.testing.assert_array_equal(clean.lower[upto], poisoned.lower[upto])
    np.testing.assert_array_equal(clean.upper[upto], poisoned.upper[upto])


def test_empty_history_falls_back_to_static_cqr() -> None:
    _, pooled, _ = medium_models()
    rows = medium_splits().test
    empty = RollingCQR(pooled, rows.iloc[:0])
    pd.testing.assert_frame_equal(empty.predict(rows), pooled.predict(rows))


@pytest.mark.parametrize("n_in_window", [0, 1, 29, 30, 31])
def test_window_with_too_few_points_falls_back(n_in_window: int) -> None:
    config = medium_config()
    assert config.rolling_min_points == 30
    day = medium_splits().test["as_of"].iloc[0]
    inside = day.toordinal() - 1
    outside = day.toordinal() - config.rolling_window_days - 1
    dates = np.array([outside] * 50 + [inside] * n_in_window, dtype=np.int64)
    window_values = np.full(len(dates), 7.0)
    window_values[:50] = -1.0
    static = np.array([123.0])
    history = ScoreHistory(
        dates=dates,
        scores={a: window_values for a in config.alphas},
        static={a: static for a in config.alphas},
    )
    got = window_scores(history, 0.10, day, config)
    if n_in_window < config.rolling_min_points:
        np.testing.assert_array_equal(got, static)
    else:
        np.testing.assert_array_equal(got, np.full(n_in_window, 7.0))


def test_window_excludes_the_valuation_date_itself() -> None:
    config = medium_config()
    day = medium_splits().test["as_of"].iloc[0]
    dates = np.array([day.toordinal() - 1] * 40 + [day.toordinal()] * 40, dtype=np.int64)
    values = np.concatenate([np.zeros(40), np.ones(40)])
    history = ScoreHistory(
        dates=dates,
        scores={a: values for a in config.alphas},
        static={a: np.array([9.0]) for a in config.alphas},
    )
    np.testing.assert_array_equal(window_scores(history, 0.10, day, config), np.zeros(40))


def test_rolling_rejects_mondrian_model() -> None:
    _, _, mondrian = medium_models()
    with pytest.raises(ValueError, match="pooled"):
        RollingCQR(mondrian, medium_splits().calibration)
