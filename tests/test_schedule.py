"""Coupon schedule and business-day calendar."""

from __future__ import annotations

from datetime import date

import pytest

from yubival.data.calendar import business_days, first_cycle_date
from yubival.pricing.schedule import accrual_state, add_months, coupon_schedule


def test_add_months_across_year_end_and_february() -> None:
    assert add_months(date(2024, 1, 15), -6) == date(2023, 7, 15)
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)
    assert add_months(date(2024, 6, 15), 12) == date(2025, 6, 15)


def test_regular_semiannual_schedule_counts_payments() -> None:
    # Five years, semi-annual: the anchor plus ten payment dates.
    schedule = coupon_schedule(date(2029, 6, 15), 2, date(2024, 6, 15))
    assert schedule[0] == date(2024, 6, 15)
    assert schedule[1] == date(2024, 12, 15)
    assert schedule[-1] == date(2029, 6, 15)
    assert len(schedule) == 11


def test_accrual_on_a_coupon_date_has_a_full_period_remaining() -> None:
    state = accrual_state(date(2029, 6, 15), 2, date(2024, 6, 15), "30/360", date(2024, 6, 15))
    assert state.previous_coupon == date(2024, 6, 15)
    assert state.next_coupon == date(2024, 12, 15)
    assert state.n_remaining == 10
    assert state.elapsed_fraction == 0.0
    assert state.remaining_fraction == 1.0


def test_accrual_steps_forward_on_the_next_coupon_date() -> None:
    state = accrual_state(date(2029, 6, 15), 2, date(2024, 6, 15), "ACT/ACT", date(2024, 12, 15))
    assert state.previous_coupon == date(2024, 12, 15)
    assert state.next_coupon == date(2025, 6, 15)
    assert state.n_remaining == 9
    assert state.elapsed_fraction == 0.0


def test_mid_period_30_360_fraction_is_one_half() -> None:
    state = accrual_state(date(2029, 6, 15), 2, date(2024, 6, 15), "30/360", date(2024, 9, 15))
    assert state.previous_coupon == date(2024, 6, 15)
    assert state.next_coupon == date(2024, 12, 15)
    assert state.elapsed_fraction == pytest.approx(90 / 180)
    assert state.remaining_fraction == pytest.approx(0.5)
    assert state.n_remaining == 10


def test_one_remaining_payment_when_maturity_is_inside_the_period() -> None:
    # Dated 15 Feb, maturity 15 Aug, settlement 1 Jul: one cashflow, and the
    # remaining life (45 days) is shorter than the coupon period.
    state = accrual_state(date(2024, 8, 15), 2, date(2024, 2, 15), "ACT/ACT", date(2024, 7, 1))
    assert state.n_remaining == 1
    assert state.next_coupon == date(2024, 8, 15)
    assert (date(2024, 8, 15) - date(2024, 7, 1)).days < (
        date(2024, 8, 15) - date(2024, 2, 15)
    ).days


def test_irregular_stub_is_rejected() -> None:
    with pytest.raises(ValueError, match="not on the regular"):
        coupon_schedule(date(2029, 6, 15), 2, date(2024, 6, 16))


def test_settlement_on_maturity_is_rejected() -> None:
    with pytest.raises(ValueError, match="maturity"):
        accrual_state(date(2026, 6, 15), 2, date(2024, 6, 15), "30/360", date(2026, 6, 15))


def test_first_cycle_date_respects_the_month_offset() -> None:
    # (month - 1) % 6 == 5 selects June and December. 3 Jan is before 15 Jun.
    assert first_cycle_date(date(2022, 1, 3), 6, 5, 15) == date(2022, 6, 15)


def test_business_days_skip_weekends() -> None:
    # 3 Jan 2022 is a Monday.
    days = business_days(date(2022, 1, 3), 6)
    assert days[0] == date(2022, 1, 3)
    assert days[4] == date(2022, 1, 7)
    assert days[5] == date(2022, 1, 10)
    assert all(day.weekday() < 5 for day in days)


def test_business_days_reject_a_weekend_start() -> None:
    with pytest.raises(ValueError, match="weekday"):
        business_days(date(2022, 1, 1), 1)
