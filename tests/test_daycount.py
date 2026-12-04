"""Hand-computed day-count cases."""

from __future__ import annotations

from datetime import date

import pytest

from yubival.pricing.daycount import day_count_days, period_fraction, year_fraction


def test_thirty_360_regular_semiannual_period_is_180_days() -> None:
    # 15 Jan to 15 Jul is six 30-day months.
    start = date(2020, 1, 15)
    end = date(2020, 7, 15)
    assert day_count_days(start, end, "30/360") == 180
    assert year_fraction(start, end, "30/360") == pytest.approx(0.5)


def test_thirty_360_us_keeps_a_31st_when_the_start_day_is_below_30() -> None:
    # D1 = 15 is not rewritten. D2 = 31 stays 31 because D1 < 30.
    # Days = 31 - 15 = 16. The European convention would have forced D2 to 30.
    assert day_count_days(date(2023, 1, 15), date(2023, 1, 31), "30/360") == 16


def test_thirty_360_us_jan_30_to_jan_31_is_zero_days() -> None:
    # D1 = 30, D2 = 31 and D1 >= 30, so D2 becomes 30. The span counts as 0.
    assert day_count_days(date(2023, 1, 30), date(2023, 1, 31), "30/360") == 0


def test_thirty_360_does_not_rewrite_february() -> None:
    # EOM flag is off, so 28 Feb is not changed to 30. One 30-day month remains.
    assert day_count_days(date(2023, 2, 28), date(2023, 3, 28), "30/360") == 30


def test_actual_days_match_the_calendar() -> None:
    # 2023 is not a leap year. 15 Jan to 15 Apr:
    # 16 days left in January + 28 in February + 31 in March + 15 in April = 90.
    assert (date(2023, 4, 15) - date(2023, 1, 15)).days == 16 + 28 + 31 + 15
    assert day_count_days(date(2023, 1, 15), date(2023, 4, 15), "ACT/ACT") == 90
    # 15 Jan to 15 Jul = 90 + 15 days left in April + 31 + 30 + 15 = 181.
    assert day_count_days(date(2023, 1, 15), date(2023, 7, 15), "ACT/ACT") == 90 + 15 + 31 + 30 + 15


def test_act_act_icma_full_period_year_fraction_is_one_over_frequency() -> None:
    start = date(2023, 1, 15)
    end = date(2023, 7, 15)
    got = year_fraction(start, end, "ACT/ACT", period_start=start, period_end=end, frequency=2)
    assert got == pytest.approx(0.5)
    assert period_fraction(start, end, start, end, "ACT/ACT") == pytest.approx(1.0)


def test_act_act_requires_the_enclosing_period() -> None:
    with pytest.raises(ValueError, match="coupon period"):
        year_fraction(date(2023, 1, 15), date(2023, 4, 15), "ACT/ACT")


def test_reversed_span_is_rejected() -> None:
    with pytest.raises(ValueError, match="precedes"):
        day_count_days(date(2024, 6, 15), date(2024, 6, 14), "30/360")
