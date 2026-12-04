"""Matrix baseline: interpolation, fallback, interval invariants, edge cases."""

from __future__ import annotations

import itertools
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from yubival.config import Config
from yubival.data.generator import generate
from yubival.features.dataset import build_dataset
from yubival.features.point_in_time import LABEL_COLUMN, build_features
from yubival.models.matrix_baseline import MatrixBaseline

from market_cache import small_config, small_market, small_splits, small_spreads

LEVELS = Config().coverage_levels()


def _fitted(seed: int = 123) -> MatrixBaseline:
    splits = small_splits(seed)
    config = small_config(seed)
    return MatrixBaseline(config).fit(splits.train_trades).calibrate(splits.calibration)


def _assert_interval_invariants(pred: pd.DataFrame) -> None:
    values = pred.to_numpy()
    assert np.isfinite(values).all()
    point = pred["spread_bps"]
    for level in LEVELS:
        assert (pred[f"lower_{level}"] <= point).all()
        assert (point <= pred[f"upper_{level}"]).all()
    for narrow, wide in itertools.pairwise(LEVELS):
        assert (pred[f"lower_{wide}"] <= pred[f"lower_{narrow}"]).all()
        assert (pred[f"upper_{narrow}"] <= pred[f"upper_{wide}"]).all()


def test_output_columns() -> None:
    splits = small_splits()
    pred = _fitted().predict(splits.test)
    assert list(pred.columns) == [
        "spread_bps",
        "lower_80",
        "upper_80",
        "lower_90",
        "upper_90",
        "lower_95",
        "upper_95",
    ]
    assert len(pred) == len(splits.test)


def test_baseline_intervals() -> None:
    splits = small_splits()
    model = _fitted()
    for frame in (splits.test, splits.issuer_holdout, splits.calibration):
        _assert_interval_invariants(model.predict(frame))


@given(
    spreads=st.lists(
        st.floats(min_value=-50.0, max_value=3000.0, allow_nan=False), min_size=40, max_size=120
    ),
    residuals=st.lists(
        st.floats(min_value=-500.0, max_value=500.0, allow_nan=False), min_size=40, max_size=120
    ),
    tenor_seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_intervals_contain_point_and_nest(
    spreads: list[float], residuals: list[float], tenor_seed: int
) -> None:
    config = Config()
    rng = np.random.default_rng(tenor_seed)
    trades = pd.DataFrame(
        {
            "rating": rng.choice(np.array(config.ratings), len(spreads)),
            "tenor_years": rng.uniform(0.1, 30.0, len(spreads)),
            "spread_bps": spreads,
        }
    )
    model = MatrixBaseline(config).fit(trades)
    cal = pd.DataFrame(
        {
            "rating": rng.choice(np.array(config.ratings), len(residuals)),
            "tenor_years": rng.uniform(0.1, 30.0, len(residuals)),
        }
    )
    cal[LABEL_COLUMN] = model.predict_point(cal) + np.array(residuals)
    model.calibrate(cal)
    rows = pd.DataFrame(
        {
            "rating": list(config.ratings) * 3,
            "tenor_years": np.repeat([0.05, 6.0, 45.0], len(config.ratings)),
        }
    )
    _assert_interval_invariants(model.predict(rows))


def test_interpolation_between_bucket_anchors() -> None:
    config = Config()
    trades = pd.DataFrame(
        {
            "rating": ["BBB"] * 10,
            "tenor_years": [1.0] * 5 + [3.0] * 5,
            "spread_bps": [100.0] * 5 + [200.0] * 5,
        }
    )
    model = MatrixBaseline(config).fit(trades)
    rows = pd.DataFrame({"rating": ["BBB"] * 4, "tenor_years": [0.5, 1.0, 2.0, 20.0]})
    # Anchors (1, 100) and (3, 200): halfway is 150, flat outside.
    np.testing.assert_allclose(model.predict_point(rows), [100.0, 100.0, 150.0, 200.0])


def test_empty_bucket_borrows_from_the_nearest_rating() -> None:
    config = Config()
    trades = pd.DataFrame(
        {
            "rating": ["A"] * 5 + ["BB"] * 5,
            "tenor_years": [3.0] * 10,
            "spread_bps": [100.0] * 5 + [300.0] * 5,
        }
    )
    model = MatrixBaseline(config).fit(trades)
    rows = pd.DataFrame({"rating": ["AAA", "A", "BBB", "BB", "CCC"], "tenor_years": [3.0] * 5})
    # BBB is one notch from both A and BB, so it averages them.
    np.testing.assert_allclose(model.predict_point(rows), [100.0, 100.0, 200.0, 300.0, 300.0])


def test_predict_before_calibrate_raises() -> None:
    model = MatrixBaseline(small_config()).fit(small_splits().train_trades)
    with pytest.raises(RuntimeError, match="calibrate"):
        model.predict(small_splits().test)


def test_unknown_rating_is_rejected() -> None:
    model = _fitted()
    with pytest.raises(ValueError, match="unknown ratings"):
        model.predict(pd.DataFrame({"rating": ["D"], "tenor_years": [5.0]}))


def test_bond_with_no_trades_gets_a_valid_prediction() -> None:
    market = small_market()
    traded = set(market.trades["bond_id"])
    splits = small_splits()
    rows = splits.test[~splits.test["bond_id"].isin(traded)]
    assert len(rows) > 0
    _assert_interval_invariants(_fitted().predict(rows))


def test_new_issuer_gets_a_valid_prediction() -> None:
    market = small_market()
    template = market.bonds[market.bonds["rating"] == "CCC"].iloc[0].to_dict()
    as_of = list(market.curves["date"])[-1]
    template.update(
        {
            "bond_id": "NEW001",
            "issuer_id": "ISS_NEW",
            "issue_date": as_of - timedelta(days=365),
            "maturity_date": as_of + timedelta(days=3650),
        }
    )
    bonds = pd.concat([market.bonds, pd.DataFrame([template])], ignore_index=True)
    frame = build_features(bonds, small_spreads(), [as_of], small_config())
    row = frame[frame["bond_id"] == "NEW001"]
    assert len(row) == 1
    _assert_interval_invariants(_fitted().predict(row))


def test_predictions_are_deterministic() -> None:
    config = small_config(seed=321)
    first_splits = build_dataset(generate(config), config)
    second_splits = build_dataset(generate(config), config)
    first = MatrixBaseline(config).fit(first_splits.train_trades)
    second = MatrixBaseline(config).fit(second_splits.train_trades)
    first.calibrate(first_splits.calibration)
    second.calibrate(second_splits.calibration)
    a = first.predict(first_splits.test).to_numpy()
    b = second.predict(second_splits.test).to_numpy()
    assert a.tobytes() == b.tobytes()
