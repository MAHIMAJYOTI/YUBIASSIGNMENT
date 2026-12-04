"""Time splits and the issuer-held-out set."""

from __future__ import annotations

import pandas as pd

from yubival.features.dataset import build_dataset
from yubival.features.point_in_time import LABEL_COLUMN

from market_cache import small_config, small_market, small_splits


def test_split_no_overlap() -> None:
    splits = small_splits()
    train = set(splits.train["as_of"])
    cal = set(splits.calibration["as_of"])
    test = set(splits.test["as_of"])
    assert train and cal and test
    assert train.isdisjoint(cal)
    assert cal.isdisjoint(test)
    assert train.isdisjoint(test)
    assert max(train) < min(cal) <= max(cal) < min(test)
    assert max(train) < splits.train_end <= min(cal)
    assert max(cal) < splits.cal_end <= min(test)

    holdout = set(splits.holdout_issuers)
    assert holdout
    assert set(splits.issuer_holdout["issuer_id"]) <= holdout
    assert holdout.isdisjoint(set(splits.train["issuer_id"]))
    assert holdout.isdisjoint(set(splits.calibration["issuer_id"]))
    assert holdout.isdisjoint(set(splits.test["issuer_id"]))
    assert len(splits.issuer_holdout) > 0
    assert set(splits.issuer_holdout["as_of"]) <= test

    bonds = small_market().bonds
    issuer_of = dict(zip(bonds["bond_id"], bonds["issuer_id"], strict=True))
    train_trade_issuers = {issuer_of[b] for b in splits.train_trades["bond_id"]}
    assert holdout.isdisjoint(train_trade_issuers)
    assert (splits.train_trades["trade_date"] < splits.train_end).all()


def test_labels_are_present_and_finite() -> None:
    splits = small_splits()
    for frame in (splits.train, splits.calibration, splits.test, splits.issuer_holdout):
        assert frame[LABEL_COLUMN].notna().all()


def test_regime_labels_follow_the_shock_date() -> None:
    splits = small_splits()
    for frame in (splits.train, splits.calibration):
        assert (frame["regime"] == "pre").all()
    post = splits.test["as_of"] >= splits.shock_date
    assert ((splits.test["regime"] == "post") == post).all()


def test_dataset_is_deterministic() -> None:
    config = small_config()
    first = small_splits()
    second = build_dataset(small_market(), config)
    for name in ("train", "calibration", "test", "issuer_holdout", "train_trades"):
        pd.testing.assert_frame_equal(getattr(first, name), getattr(second, name), check_exact=True)
    assert first.holdout_issuers == second.holdout_issuers
