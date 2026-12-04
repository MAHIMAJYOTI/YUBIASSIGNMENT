"""Pricer identities.

The closed forms below are written out independently of the implementation:
a par bond is worth face, and a zero is a single discounted principal.
"""

from __future__ import annotations

import itertools
from datetime import date

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from yubival.pricing import (
    BondTerms,
    accrued_interest,
    clean_price_from_yield,
    dirty_price_from_yield,
    dv01,
    modified_duration,
    price_from_yield,
    yield_from_clean_price,
    yield_from_dirty_price,
)
from yubival.pricing.daycount import DayCount
from yubival.pricing.schedule import add_months

_FREQUENCIES = (1, 2, 4)
_DAY_COUNTS: tuple[DayCount, ...] = ("30/360", "ACT/ACT")


def _bond(
    *,
    coupon: float,
    years: int,
    frequency: int,
    day_count: DayCount,
    dated: date = date(2024, 6, 15),
    face: float = 100.0,
) -> BondTerms:
    return BondTerms(
        coupon=coupon,
        maturity=add_months(dated, 12 * years),
        frequency=frequency,
        day_count=day_count,
        dated_date=dated,
        face=face,
    )


@pytest.mark.parametrize("frequency", _FREQUENCIES)
@pytest.mark.parametrize("day_count", _DAY_COUNTS)
def test_price_equals_par_when_coupon_equals_yield_on_a_coupon_date(
    frequency: int, day_count: DayCount
) -> None:
    dated = date(2020, 6, 15)
    terms = _bond(coupon=0.05, years=10, frequency=frequency, day_count=day_count, dated=dated)
    # A later coupon date, so this is not only the dated-date special case.
    settlement = date(2024, 6, 15)
    result = price_from_yield(terms, settlement, 0.05)
    assert result.accrued == pytest.approx(0.0, abs=1e-12)
    assert result.dirty == pytest.approx(100.0, abs=1e-8)
    assert result.clean == pytest.approx(100.0, abs=1e-8)


def test_par_price_scales_with_face() -> None:
    terms = _bond(coupon=0.04, years=4, frequency=2, day_count="30/360", face=1000.0)
    clean = clean_price_from_yield(terms, date(2024, 6, 15), 0.04)
    assert clean == pytest.approx(1000.0, abs=1e-8)


def test_zero_coupon_closed_form_on_a_coupon_date() -> None:
    # Five years, semi-annual bond basis, yield 4%. Ten periods remain.
    # P = 100 / (1.02 ** 10).
    terms = _bond(coupon=0.0, years=5, frequency=2, day_count="ACT/ACT")
    settlement = date(2024, 6, 15)
    expected = 100.0 / (1.02**10)
    assert dirty_price_from_yield(terms, settlement, 0.04) == pytest.approx(expected, abs=1e-10)
    assert accrued_interest(terms, settlement) == 0.0


def test_zero_coupon_closed_form_mid_period_30_360() -> None:
    # Settlement is halfway through a 30/360 semi-annual period, so w = 0.5.
    # Ten coupons remain and the principal exponent is 9.5 periods.
    # P = 100 / (1.02 ** 9.5).
    terms = _bond(coupon=0.0, years=5, frequency=2, day_count="30/360")
    settlement = date(2024, 9, 15)
    expected = 100.0 / (1.02**9.5)
    assert dirty_price_from_yield(terms, settlement, 0.04) == pytest.approx(expected, abs=1e-10)


def test_undiscounted_dirty_price_is_the_sum_of_cashflows() -> None:
    # Two-year 6% semi-annual bond on a coupon date: four coupons of 3 plus 100.
    terms = _bond(coupon=0.06, years=2, frequency=2, day_count="30/360")
    assert dirty_price_from_yield(terms, date(2024, 6, 15), 0.0) == pytest.approx(112.0, abs=1e-12)


def test_accrued_30_360_matches_hand_computation() -> None:
    terms = _bond(coupon=0.06, years=5, frequency=2, day_count="30/360")
    # 15 Jun to 15 Sep is 90/360 days. The semi-annual period is 180 days.
    # Coupon payment = 100 * 0.06 / 2 = 3. Accrued = 3 * 90/180 = 1.5.
    assert accrued_interest(terms, date(2024, 9, 15)) == pytest.approx(1.5, abs=1e-12)
    # One day later the numerator is 1 day, so accrued = 3 / 180.
    assert accrued_interest(terms, date(2024, 6, 16)) == pytest.approx(3.0 / 180.0, abs=1e-12)
    assert accrued_interest(terms, date(2024, 6, 15)) == 0.0


def test_accrued_act_act_matches_hand_computation() -> None:
    dated = date(2023, 1, 15)
    terms = _bond(coupon=0.06, years=4, frequency=2, day_count="ACT/ACT", dated=dated)
    # 15 Jan 2023 to 15 Apr 2023 is 90 actual days. The period to 15 Jul is 181.
    # Accrued = 3 * 90/181.
    assert (date(2023, 4, 15) - date(2023, 1, 15)).days == 90
    assert (date(2023, 7, 15) - date(2023, 1, 15)).days == 181
    assert accrued_interest(terms, date(2023, 4, 15)) == pytest.approx(3.0 * 90 / 181, abs=1e-12)


def test_accrued_act_act_one_day_and_annual_30_360() -> None:
    semi = _bond(coupon=0.06, years=5, frequency=2, day_count="ACT/ACT")
    # 15 Jun 2024 to 15 Dec 2024 is 183 actual days. One day accrues 3/183.
    assert (date(2024, 12, 15) - date(2024, 6, 15)).days == 183
    assert accrued_interest(semi, date(2024, 6, 16)) == pytest.approx(3.0 / 183.0, abs=1e-12)

    annual = BondTerms(
        coupon=0.04,
        maturity=date(2028, 1, 15),
        frequency=1,
        day_count="30/360",
        dated_date=date(2024, 1, 15),
    )
    # 15 Jan to 15 Jul is 180/360 of a 360-day annual period. Payment = 4.
    # Accrued = 4 * 180/360 = 2.
    assert accrued_interest(annual, date(2024, 7, 15)) == pytest.approx(2.0, abs=1e-12)


def test_quarterly_30_360_accrued() -> None:
    terms = BondTerms(
        coupon=0.08,
        maturity=date(2026, 6, 15),
        frequency=4,
        day_count="30/360",
        dated_date=date(2024, 3, 15),
    )
    # 15 Mar to 15 Apr is 30 days of a 90-day quarter. Payment = 2.
    # Accrued = 2 * 30/90.
    assert accrued_interest(terms, date(2024, 4, 15)) == pytest.approx(2.0 * 30 / 90, abs=1e-12)


def test_clean_plus_accrued_equals_dirty() -> None:
    terms = _bond(coupon=0.07, years=6, frequency=2, day_count="ACT/ACT")
    settlement = date(2024, 8, 17)
    dirty = dirty_price_from_yield(terms, settlement, 0.06)
    accrued = accrued_interest(terms, settlement)
    clean = clean_price_from_yield(terms, settlement, 0.06)
    assert clean + accrued == pytest.approx(dirty, abs=1e-12)
    assert accrued > 0.0


def test_price_is_strictly_decreasing_in_yield() -> None:
    terms = _bond(coupon=0.05, years=7, frequency=2, day_count="30/360")
    settlement = date(2024, 8, 17)
    yields = (-0.01, 0.0, 0.02, 0.05, 0.08, 0.15)
    prices = [dirty_price_from_yield(terms, settlement, ytm) for ytm in yields]
    assert all(left > right for left, right in itertools.pairwise(prices))


@pytest.mark.parametrize("ytm", [-0.01, 0.0, 0.03, 0.06, 0.12])
def test_yield_price_round_trip(ytm: float) -> None:
    terms = _bond(coupon=0.05, years=8, frequency=2, day_count="ACT/ACT")
    settlement = date(2024, 9, 2)
    dirty = dirty_price_from_yield(terms, settlement, ytm)
    solved = yield_from_dirty_price(terms, settlement, dirty)
    assert abs(solved - ytm) < 1e-8
    clean = clean_price_from_yield(terms, settlement, ytm)
    solved_clean = yield_from_clean_price(terms, settlement, clean)
    assert abs(solved_clean - ytm) < 1e-8


def test_dv01_is_positive_and_matches_a_central_difference() -> None:
    terms = _bond(coupon=0.045, years=5, frequency=2, day_count="30/360")
    settlement = date(2024, 6, 15)
    ytm = 0.05
    analytic = dv01(terms, settlement, ytm)
    bump = 1e-4
    up = dirty_price_from_yield(terms, settlement, ytm + bump)
    down = dirty_price_from_yield(terms, settlement, ytm - bump)
    finite_difference = -(up - down) / (2.0 * bump) * 1e-4
    assert analytic > 0.0
    assert modified_duration(terms, settlement, ytm) > 0.0
    assert analytic == pytest.approx(finite_difference, rel=1e-4, abs=1e-6)


def test_short_bond_round_trip_and_positive_dv01() -> None:
    # Maturity is inside the current semi-annual period.
    terms = BondTerms(
        coupon=0.05,
        maturity=date(2024, 8, 15),
        frequency=2,
        day_count="ACT/ACT",
        dated_date=date(2024, 2, 15),
    )
    settlement = date(2024, 7, 1)
    dirty = dirty_price_from_yield(terms, settlement, 0.06)
    solved = yield_from_dirty_price(terms, settlement, dirty)
    assert abs(solved - 0.06) < 1e-8
    assert dv01(terms, settlement, 0.06) > 0.0
    assert dirty_price_from_yield(terms, settlement, -0.01) > dirty


def test_negative_yield_is_above_the_zero_yield_price() -> None:
    terms = _bond(coupon=0.03, years=3, frequency=1, day_count="30/360")
    settlement = date(2024, 6, 15)
    assert dirty_price_from_yield(terms, settlement, -0.01) > dirty_price_from_yield(
        terms, settlement, 0.0
    )


def test_invalid_terms_and_prices_are_rejected() -> None:
    with pytest.raises(ValueError, match="frequency"):
        BondTerms(
            coupon=0.05,
            maturity=date(2026, 6, 15),
            frequency=3,
            day_count="30/360",
            dated_date=date(2024, 6, 15),
        )
    terms = _bond(coupon=0.05, years=2, frequency=2, day_count="30/360")
    with pytest.raises(ValueError, match="maturity"):
        dirty_price_from_yield(terms, terms.maturity, 0.05)
    with pytest.raises(ValueError, match="positive"):
        yield_from_dirty_price(terms, date(2024, 6, 15), 0.0)
    with pytest.raises(ValueError, match="dated date"):
        BondTerms(
            coupon=0.05,
            maturity=date(2029, 6, 15),
            frequency=2,
            day_count="30/360",
            dated_date=date(2024, 6, 16),
        )


@given(data=st.data())
def test_property_price_decreases_in_yield(data: st.DataObject) -> None:
    terms, settlement = data.draw(_terms())
    ytm = data.draw(_yield_value())
    gap = data.draw(
        st.floats(min_value=1e-4, max_value=0.05, allow_nan=False, allow_infinity=False)
    )
    higher = ytm + gap
    assume(higher < 0.5)
    low = dirty_price_from_yield(terms, settlement, ytm)
    high = dirty_price_from_yield(terms, settlement, higher)
    assert low > high


@given(data=st.data())
def test_property_round_trip(data: st.DataObject) -> None:
    terms, settlement = data.draw(_terms())
    ytm = data.draw(_yield_value())
    dirty = dirty_price_from_yield(terms, settlement, ytm)
    solved = yield_from_dirty_price(terms, settlement, dirty)
    assert abs(solved - ytm) < 1e-8


@given(data=st.data())
def test_property_par_on_a_coupon_date(data: st.DataObject) -> None:
    coupon = data.draw(
        st.floats(min_value=0.0, max_value=0.12, allow_nan=False, allow_infinity=False, width=64)
    )
    frequency = data.draw(st.sampled_from(_FREQUENCIES))
    day_count = data.draw(st.sampled_from(_DAY_COUNTS))
    years = data.draw(st.integers(min_value=1, max_value=30))
    terms = _bond(coupon=coupon, years=years, frequency=frequency, day_count=day_count)
    result = price_from_yield(terms, date(2024, 6, 15), coupon)
    assert result.accrued == pytest.approx(0.0, abs=1e-12)
    assert result.clean == pytest.approx(terms.face, abs=1e-8)


@st.composite
def _terms(draw: st.DrawFn) -> tuple[BondTerms, date]:
    frequency = draw(st.sampled_from(_FREQUENCIES))
    day_count = draw(st.sampled_from(_DAY_COUNTS))
    years = draw(st.integers(min_value=1, max_value=30))
    coupon = draw(
        st.floats(min_value=0.0, max_value=0.12, allow_nan=False, allow_infinity=False, width=64)
    )
    on_coupon = draw(st.booleans())
    terms = _bond(coupon=coupon, years=years, frequency=frequency, day_count=day_count)
    settlement = date(2024, 6, 15) if on_coupon else date(2024, 8, 17)
    return terms, settlement


def _yield_value() -> st.SearchStrategy[float]:
    return st.floats(
        min_value=-0.02, max_value=0.25, allow_nan=False, allow_infinity=False, width=64
    )
