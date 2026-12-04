"""Point-in-time features: hand-computed values, no lookahead, edge cases."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from yubival.config import Config
from yubival.features.point_in_time import FEATURE_COLUMNS, LABEL_COLUMN, build_features
from yubival.features.trade_spreads import observed_trade_spreads

from market_cache import small_config, small_market, small_spreads

AS_OF = date(2022, 3, 1)


def _bond(bond_id: str, issuer: str, sector: str, rating: str) -> dict[str, object]:
    return {
        "bond_id": bond_id,
        "issuer_id": issuer,
        "sector": sector,
        "rating": rating,
        "seniority": "Senior Unsecured",
        "coupon": 0.05,
        "issue_date": date(2020, 3, 15),
        "maturity_date": date(2030, 3, 15),
        "frequency": 2,
        "day_count": "30/360",
        "callable": False,
        "face": 100.0,
    }


def _toy() -> tuple[pd.DataFrame, pd.DataFrame]:
    bonds = pd.DataFrame(
        [
            _bond("B1", "ISS1", "Energy", "BBB"),
            _bond("B2", "ISS1", "Energy", "BBB"),
            _bond("B3", "ISS2", "Energy", "BBB"),
            _bond("B4", "ISS3", "Utilities", "AA"),
        ]
    )
    rows = [
        (1, "B1", date(2022, 1, 10), 1e6, 100.0),
        (2, "B1", date(2022, 2, 10), 1e6, 110.0),
        (3, "B1", date(2022, 2, 20), 3e6, 130.0),
        (4, "B1", AS_OF, 1e6, 999.0),
        (5, "B2", date(2022, 2, 15), 1e6, 200.0),
        (6, "B2", date(2022, 2, 16), 1e6, 220.0),
        (7, "B3", date(2022, 2, 25), 1e6, 300.0),
        (8, "B3", date(2022, 3, 5), 1e6, 999.0),
    ]
    spreads = pd.DataFrame(
        {
            "trade_id": [r[0] for r in rows],
            "bond_id": [r[1] for r in rows],
            "trade_date": pd.Series([r[2] for r in rows], dtype=object),
            "size": [r[3] for r in rows],
            "spread_bps": [r[4] for r in rows],
            "tenor_years": [(date(2030, 3, 15) - r[2]).days / 365.25 for r in rows],
        }
    )
    return bonds, spreads


def test_hand_computed_features() -> None:
    bonds, spreads = _toy()
    frame = build_features(bonds, spreads, [AS_OF], Config()).set_index("bond_id")

    b1 = frame.loc["B1"]
    # The 999 print is on the as-of date, so the last trade is the 130 on 20 Feb.
    assert b1["last_spread_bps"] == 130.0
    assert b1["last_trade_age_days"] == 9.0
    # 30-day window starts 30 Jan: (110 * 1 + 130 * 3) / 4 = 125.
    assert b1["sw_spread_30d_bps"] == pytest.approx(125.0)
    assert b1["n_trades_30d"] == 2.0
    assert b1["n_trades_90d"] == 3.0
    assert b1["liquidity_bucket"] == 2
    # Fewer than slope_min_trades past trades, so the tenor slope is zero.
    assert b1["tenor_slope_bps"] == 0.0
    # Issuer peer is B2 only: median(200, 220) = 210 with 2 trades.
    assert b1["issuer_comp_spread_bps"] == pytest.approx(210.0)
    assert b1["issuer_comp_n"] == 2.0
    # Sector x rating peers: B2 (210, n=2) and B3 (300, n=1) -> 720 / 3 = 240.
    assert b1["sector_rating_comp_spread_bps"] == pytest.approx(240.0)
    assert b1["n_comparables"] == 3.0
    assert b1["tenor_years"] == pytest.approx((date(2030, 3, 15) - AS_OF).days / 365.25)

    b2 = frame.loc["B2"]
    # B1 window median(100, 110, 130) = 110 over 3 trades.
    assert b2["issuer_comp_spread_bps"] == pytest.approx(110.0)
    # B1 (110, 3) and B3 (300, 1): (330 + 300) / 4 = 157.5.
    assert b2["sector_rating_comp_spread_bps"] == pytest.approx(157.5)

    b3 = frame.loc["B3"]
    # The 5 Mar print is in the future. The 25 Feb print is the last one.
    assert b3["last_spread_bps"] == 300.0
    assert np.isnan(b3["issuer_comp_spread_bps"])
    assert b3["has_issuer_comp"] == 0.0
    assert b3["issuer_comp_n"] == 0.0
    # B1 (110, 3) and B2 (210, 2): (330 + 420) / 5 = 150.
    assert b3["sector_rating_comp_spread_bps"] == pytest.approx(150.0)

    b4 = frame.loc["B4"]
    for column in ("last_spread_bps", "sw_spread_30d_bps", "issuer_comp_spread_bps"):
        assert np.isnan(b4[column])
    assert np.isnan(b4["sector_rating_comp_spread_bps"])
    assert b4["has_last_trade"] == 0.0
    assert b4["has_sector_rating_comp"] == 0.0
    assert b4["liquidity_bucket"] == 0


def test_label_is_not_a_feature() -> None:
    assert LABEL_COLUMN not in FEATURE_COLUMNS
    assert not any("true" in column for column in FEATURE_COLUMNS)


def test_has_flags_match_missing_values() -> None:
    market = small_market()
    dates = list(market.curves["date"])[20::5]
    frame = build_features(market.bonds, small_spreads(), dates, small_config())
    pairs = {
        "has_last_trade": "last_spread_bps",
        "has_sw_spread_30d": "sw_spread_30d_bps",
        "has_issuer_comp": "issuer_comp_spread_bps",
        "has_sector_rating_comp": "sector_rating_comp_spread_bps",
    }
    for flag, value in pairs.items():
        assert (frame[flag].to_numpy() == np.isfinite(frame[value].to_numpy())).all()
    assert np.isnan(frame["last_spread_bps"]).any()
    assert np.isfinite(frame["last_spread_bps"]).any()


@given(
    day_index=st.integers(min_value=1, max_value=59),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_no_lookahead(day_index: int, seed: int) -> None:
    """Rewriting, deleting, or adding trades on or after as_of changes nothing."""
    config = small_config()
    market = small_market()
    as_of = list(market.curves["date"])[day_index]
    baseline = build_features(market.bonds, small_spreads(), [as_of], config)

    rng = np.random.default_rng(seed)
    trades = market.trades.copy()
    future = (trades["trade_date"] >= as_of).to_numpy()
    shocked = trades["clean_price"].to_numpy() + np.where(
        future, rng.normal(0.0, 5.0, len(trades)), 0.0
    )
    trades["clean_price"] = np.maximum(shocked, 1.0)
    keep = ~future | (rng.random(len(trades)) < 0.5)
    trades = trades[keep]

    alive = market.bonds[
        (market.bonds["issue_date"] <= as_of) & (market.bonds["maturity_date"] > as_of)
    ]
    n_new = 25
    picked = alive.iloc[rng.integers(0, len(alive), n_new)]
    added = pd.DataFrame(
        {
            "trade_id": np.arange(10**6, 10**6 + n_new, dtype=np.int64),
            "bond_id": picked["bond_id"].to_numpy(),
            # Same-day prints are also invisible: the cut-off is strict.
            "trade_date": pd.Series([as_of] * n_new, dtype=object),
            "size": rng.uniform(1e5, 5e6, n_new),
            "clean_price": rng.uniform(60.0, 120.0, n_new),
            "is_outlier": False,
        }
    )
    trades = pd.concat([trades, added], ignore_index=True)
    spreads = observed_trade_spreads(market.bonds, trades, market.curves, config)
    perturbed = build_features(market.bonds, spreads, [as_of], config)
    pd.testing.assert_frame_equal(baseline, perturbed, check_exact=True)

    past_only = spreads[spreads["trade_date"] < as_of]
    truncated = build_features(market.bonds, past_only, [as_of], config)
    pd.testing.assert_frame_equal(baseline, truncated, check_exact=True)


def test_bond_with_no_trades() -> None:
    market = small_market()
    traded = set(market.trades["bond_id"])
    silent = [b for b in market.bonds["bond_id"] if b not in traded]
    assert silent
    as_of = list(market.curves["date"])[-1]
    frame = build_features(market.bonds, small_spreads(), [as_of], small_config())
    rows = frame[frame["bond_id"].isin(silent)]
    assert len(rows) > 0
    assert (rows["has_last_trade"] == 0.0).all()
    assert (rows["n_trades_90d"] == 0.0).all()
    assert (rows["liquidity_bucket"] == 0).all()
    assert rows["last_spread_bps"].isna().all()


def test_new_issuer() -> None:
    market = small_market()
    as_of = list(market.curves["date"])[-1]
    template = market.bonds[market.bonds["rating"] == "CCC"].iloc[0].to_dict()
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
    row = frame[frame["bond_id"] == "NEW001"].iloc[0]
    assert row["has_issuer_comp"] == 0.0
    assert row["issuer_comp_n"] == 0.0
    assert row["has_last_trade"] == 0.0
    assert row["rating"] == "CCC"


def test_determinism() -> None:
    market = small_market()
    dates = list(market.curves["date"])[20::5]
    first = build_features(market.bonds, small_spreads(), dates, small_config())
    again = observed_trade_spreads(market.bonds, market.trades, market.curves, small_config())
    second = build_features(market.bonds, again, dates, small_config())
    pd.testing.assert_frame_equal(first, second, check_exact=True)
