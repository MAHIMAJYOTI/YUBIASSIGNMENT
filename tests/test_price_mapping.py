"""Spread intervals map to correctly ordered price intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.price_mapping import price_intervals
from yubival.pricing import BondTerms, clean_price_from_yield
from yubival.pricing.daycount import parse_day_count

from market_cache import medium_config, medium_market, medium_models, medium_splits

LEVELS = medium_config().coverage_levels()


def _prices(model_index: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = medium_splits().test
    model = medium_models()[model_index]
    spreads = model.predict(rows)
    market = medium_market()
    prices = price_intervals(rows, spreads, market.bonds, market.curves, medium_config())
    return rows, spreads, prices


def test_price_lower_le_point_le_upper() -> None:
    for model_index in range(3):
        _, _, prices = _prices(model_index)
        point = prices["price_point"].to_numpy()
        assert np.isfinite(point).all()
        for level in LEVELS:
            assert (prices[f"price_lower_{level}"].to_numpy() <= point).all()
            assert (point <= prices[f"price_upper_{level}"].to_numpy()).all()


def test_price_coverage_equals_spread_coverage() -> None:
    rows, spreads, prices = _prices(2)
    market = medium_market()
    truth = pd.DataFrame({"spread_bps": rows[LABEL_COLUMN].to_numpy()}, index=rows.index)
    for level in LEVELS:
        truth[f"lower_{level}"] = truth["spread_bps"]
        truth[f"upper_{level}"] = truth["spread_bps"]
    true_price = price_intervals(rows, truth, market.bonds, market.curves, medium_config())[
        "price_point"
    ].to_numpy()
    y = rows[LABEL_COLUMN].to_numpy()
    for level in LEVELS:
        in_spread = (y >= spreads[f"lower_{level}"].to_numpy()) & (
            y <= spreads[f"upper_{level}"].to_numpy()
        )
        in_price = (true_price >= prices[f"price_lower_{level}"].to_numpy()) & (
            true_price <= prices[f"price_upper_{level}"].to_numpy()
        )
        np.testing.assert_array_equal(in_spread, in_price)


def test_point_price_matches_the_scalar_pricer() -> None:
    rows, spreads, prices = _prices(1)
    market = medium_market()
    bonds = market.bonds.set_index("bond_id")
    truth = market.ground_truth.set_index(["bond_id", "date"])
    for i in range(0, len(rows), max(1, len(rows) // 25)):
        row = rows.iloc[i]
        bond = bonds.loc[row["bond_id"]]
        terms = BondTerms(
            float(bond["coupon"]),
            bond["maturity_date"],
            int(bond["frequency"]),
            parse_day_count(str(bond["day_count"])),
            bond["issue_date"],
            float(bond["face"]),
        )
        rf = float(truth.loc[(row["bond_id"], row["as_of"]), "rf_yield"])
        ytm = rf + float(spreads["spread_bps"].iloc[i]) / 1e4
        expected = clean_price_from_yield(terms, row["as_of"], ytm)
        assert abs(float(prices["price_point"].iloc[i]) - expected) < 1e-9


def test_infinite_spread_bounds_map_to_price_bounds() -> None:
    rows = medium_splits().test.iloc[:3]
    market = medium_market()
    spreads = pd.DataFrame({"spread_bps": [100.0, 100.0, 100.0]}, index=rows.index)
    for level in LEVELS:
        spreads[f"lower_{level}"] = -np.inf
        spreads[f"upper_{level}"] = np.inf
    prices = price_intervals(rows, spreads, market.bonds, market.curves, medium_config())
    for level in LEVELS:
        assert (prices[f"price_lower_{level}"] == 0.0).all()
        assert np.isposinf(prices[f"price_upper_{level}"]).all()
