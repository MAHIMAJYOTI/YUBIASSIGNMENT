"""The array pricer and solver agree with the scalar pricer."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from hypothesis import given
from hypothesis import strategies as st

from yubival.features.trade_spreads import observed_trade_spreads
from yubival.pricing import BondTerms, accrued_interest, dirty_price_from_yield
from yubival.pricing.daycount import DayCount, parse_day_count
from yubival.pricing.schedule import accrual_state, add_months
from yubival.pricing.vectorized import cashflow_grid, dirty_prices, yields_from_dirty

from market_cache import small_config, small_market


def _grid_for(terms: list[BondTerms], settlements: list[date]):  # type: ignore[no-untyped-def]
    states = [
        accrual_state(t.maturity, t.frequency, t.dated_date, t.day_count, s)
        for t, s in zip(terms, settlements, strict=True)
    ]
    return cashflow_grid(
        np.array([t.face * t.coupon / t.frequency for t in terms]),
        np.array([t.face for t in terms]),
        np.array([s.n_remaining for s in states], dtype=np.int64),
        np.array([s.remaining_fraction for s in states]),
        np.array([float(t.frequency) for t in terms]),
    )


@st.composite
def _case(draw: st.DrawFn) -> tuple[BondTerms, date, float]:
    frequency = draw(st.sampled_from((1, 2, 4)))
    day_count: DayCount = draw(st.sampled_from(("30/360", "ACT/ACT")))
    years = draw(st.integers(min_value=1, max_value=30))
    coupon = draw(st.floats(min_value=0.0, max_value=0.15, allow_nan=False))
    dated = date(2024, 6, 15)
    terms = BondTerms(coupon, add_months(dated, 12 * years), frequency, day_count, dated)
    settlement = draw(st.sampled_from((date(2024, 6, 15), date(2024, 8, 17), date(2025, 1, 2))))
    ytm = draw(st.floats(min_value=-0.02, max_value=0.4, allow_nan=False))
    return terms, settlement, ytm


@given(cases=st.lists(_case(), min_size=1, max_size=6))
def test_vector_price_and_yield_match_scalar(cases: list[tuple[BondTerms, date, float]]) -> None:
    terms = [c[0] for c in cases]
    settlements = [c[1] for c in cases]
    ytm = np.array([c[2] for c in cases])
    grid = _grid_for(terms, settlements)
    scalar = np.array(
        [dirty_price_from_yield(t, s, y) for t, s, y in zip(terms, settlements, ytm, strict=True)]
    )
    np.testing.assert_allclose(dirty_prices(grid, ytm), scalar, rtol=1e-12, atol=1e-10)
    accrued = np.array([accrued_interest(t, s) for t, s in zip(terms, settlements, strict=True)])
    np.testing.assert_allclose(grid.accrued, accrued, atol=1e-12)
    solved = yields_from_dirty(grid, scalar)
    np.testing.assert_allclose(solved, ytm, atol=1e-10)


def test_price_outside_the_solver_range_is_nan() -> None:
    terms = BondTerms(0.05, date(2029, 6, 15), 2, "30/360", date(2024, 6, 15))
    grid = _grid_for([terms, terms], [date(2024, 6, 15)] * 2)
    # At the -50% floor this bond is worth about 100 * 1.25^10 + coupons, roughly 1300.
    # A quote of 1e6 needs a lower yield than the solver allows. 0 is not a price.
    solved = yields_from_dirty(grid, np.array([1e6, 0.0]))
    assert np.isnan(solved).all()


def test_noise_free_prints_recover_the_true_spread() -> None:
    """A print at the model price must map back to the latent spread exactly."""
    config = small_config()
    market = small_market()
    truth = market.ground_truth.iloc[::97].reset_index(drop=True)
    bonds = market.bonds.set_index("bond_id")
    prices = []
    for row in truth.to_dict("records"):
        bond = bonds.loc[row["bond_id"]]
        day: date = row["date"]
        terms = BondTerms(
            float(bond.coupon),
            bond.maturity_date,
            int(bond.frequency),
            parse_day_count(str(bond.day_count)),
            bond.issue_date,
            float(bond.face),
        )
        dirty = dirty_price_from_yield(terms, day, float(row["true_yield"]))
        prices.append(dirty - accrued_interest(terms, day))
    trades = pd.DataFrame(
        {
            "trade_id": np.arange(len(truth), dtype=np.int64),
            "bond_id": truth["bond_id"],
            "trade_date": truth["date"],
            "size": 1e6,
            "clean_price": prices,
            "is_outlier": False,
        }
    )
    spreads = observed_trade_spreads(market.bonds, trades, market.curves, config)
    assert len(spreads) == len(truth)
    merged = spreads.merge(
        truth.assign(trade_id=np.arange(len(truth), dtype=np.int64))[["trade_id", "true_spread"]],
        on="trade_id",
    )
    error_bps = merged["spread_bps"] - merged["true_spread"] * 1e4
    assert float(error_bps.abs().max()) < 1e-6
