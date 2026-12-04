"""Credit-spread support [0, inf): floor after conformal, coverage preserved."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from yubival.api.app import create_app
from yubival.eval.evaluate import label_history, shock_day_mask
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.aci import aci_predictions
from yubival.models.price_mapping import project_spread_support
from yubival.models.rolling import RollingCQR, score_history

from market_cache import medium_artifact, medium_config, medium_models, medium_splits, medium_valuer

LEVELS = medium_config().coverage_levels()


def _assert_nonneg_spreads(pred: pd.DataFrame) -> None:
    assert float(pred["spread_bps"].min()) >= 0.0
    for level in LEVELS:
        assert float(pred[f"lower_{level}"].min()) >= 0.0
        assert (pred[f"lower_{level}"].to_numpy() <= pred[f"upper_{level}"].to_numpy()).all()


def test_true_labels_are_nonnegative() -> None:
    y = medium_splits().test[LABEL_COLUMN].to_numpy(dtype=np.float64)
    assert float(y.min()) >= 0.0


def test_project_support_does_not_reduce_coverage_when_y_nonnegative() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    y = rng.uniform(0.0, 200.0, size=n)
    lower = rng.uniform(-80.0, 40.0, size=n)
    upper = lower + rng.uniform(5.0, 120.0, size=n)
    before = (y >= lower) & (y <= upper)
    frame = pd.DataFrame(
        {
            "spread_bps": rng.uniform(-20.0, 50.0, size=n),
            "lower_80": lower,
            "upper_80": upper,
            "lower_90": lower - 5.0,
            "upper_90": upper + 5.0,
            "lower_95": lower - 10.0,
            "upper_95": upper + 10.0,
        }
    )
    out = project_spread_support(frame, (80, 90, 95))
    after = (y >= out["lower_80"].to_numpy()) & (y <= out["upper_80"].to_numpy())
    assert after.sum() >= before.sum()
    assert np.all(~before | after)
    assert float(out["spread_bps"].min()) >= 0.0
    for level in (80, 90, 95):
        assert float(out[f"lower_{level}"].min()) >= 0.0


def test_all_methods_floor_spread_lowers_on_test() -> None:
    splits = medium_splits()
    baseline, pooled, mondrian = medium_models()
    history = label_history(splits)
    rolling = RollingCQR(pooled, history)
    default, _ = aci_predictions(
        pooled, splits.test, medium_config(), history=score_history(pooled, history)
    )
    for pred in (
        baseline.predict(splits.test),
        pooled.predict(splits.test),
        mondrian.predict(splits.test),
        rolling.predict(splits.test),
        default,
    ):
        _assert_nonneg_spreads(pred)


def test_api_floors_spreads_for_new_issuer_ccc_illiquid() -> None:
    artifact = medium_artifact()
    as_of = artifact.labels_through
    body = {
        "rating": "CCC",
        "sector": "Industrials",
        "seniority": "Senior Unsecured",
        "coupon": 0.12,
        "maturity_date": (as_of + timedelta(days=5 * 365)).isoformat(),
        "frequency": 2,
        "day_count": "30/360",
        "callable": False,
        "issuer_id": "NEW-ISSUER",
        "as_of": as_of.isoformat(),
        "calibration_method": "ACI",
    }
    with TestClient(create_app(valuer=medium_valuer())) as client:
        response = client.post("/value", json=body)
    assert response.status_code == 200, response.text
    out = response.json()
    assert out["liquidity_bucket"] == "illiquid"
    assert out["point_spread_bps"] >= 0.0
    for level in ("80", "90", "95"):
        assert out["spread_intervals_bps"][level]["lower"] >= 0.0


def test_clipping_does_not_reduce_test_coverage() -> None:
    """Raising negative lowers to 0 cannot uncover nonnegative labels."""
    splits = medium_splits()
    _, pooled, _ = medium_models()
    y = splits.test[LABEL_COLUMN].to_numpy(dtype=np.float64)
    assert float(y.min()) >= 0.0
    quantiles = pooled.base_quantiles(splits.test)
    corrections = {
        alpha: pooled.corrections(splits.test, alpha) for alpha in medium_config().alphas
    }
    regressors = pooled.regressors
    assert regressors is not None
    median = quantiles[:, regressors.column(0.5)]
    bounds: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    inner_lo = median
    inner_hi = median
    for alpha in sorted(medium_config().alphas, reverse=True):
        lo = quantiles[:, regressors.column(alpha / 2.0)]
        hi = quantiles[:, regressors.column(1.0 - alpha / 2.0)]
        q = corrections[alpha]
        lo = np.minimum(lo - q, inner_lo)
        hi = np.maximum(hi + q, inner_hi)
        bounds[alpha] = (lo, hi)
        inner_lo, inner_hi = lo, hi
    raw = pd.DataFrame({"spread_bps": median}, index=splits.test.index)
    for alpha, level in zip(medium_config().alphas, LEVELS, strict=True):
        raw[f"lower_{level}"] = bounds[alpha][0]
        raw[f"upper_{level}"] = bounds[alpha][1]
    clipped = project_spread_support(raw, LEVELS)
    assert (raw[[f"lower_{lv}" for lv in LEVELS]].to_numpy() < 0).any()
    for level in LEVELS:
        before = (y >= raw[f"lower_{level}"].to_numpy()) & (y <= raw[f"upper_{level}"].to_numpy())
        after = (y >= clipped[f"lower_{level}"].to_numpy()) & (
            y <= clipped[f"upper_{level}"].to_numpy()
        )
        assert after.mean() >= before.mean() - 1e-15
        assert np.all(~before | after)


def test_post_shock_aci_floors_spread_lowers() -> None:
    splits = medium_splits()
    config = medium_config()
    _, pooled, _ = medium_models()
    history = score_history(pooled, label_history(splits))
    pred, _ = aci_predictions(pooled, splits.test, config, history=history)
    _assert_nonneg_spreads(pred)
    post = (splits.test["as_of"].to_numpy() > splits.shock_date) & (
        ~shock_day_mask(splits.test, splits.shock_date)
    )
    assert bool(post.any())
    for level in LEVELS:
        assert float(pred.loc[post, f"lower_{level}"].to_numpy().min()) >= 0.0
