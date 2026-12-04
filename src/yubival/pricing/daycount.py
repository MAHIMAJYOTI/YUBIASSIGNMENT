"""Day-count conventions used by the pricer.

Two conventions are supported.

``30/360`` is 30/360 US (ISDA 2006 Bond Basis) with the end-of-month flag
off. Let the start be ``(Y1, M1, D1)`` and the end be ``(Y2, M2, D2)``.

1. If ``D1`` is 31, set ``D1 = 30``.
2. If ``D2`` is 31 and ``D1`` is 30 or 31, set ``D2 = 30``.
3. The day count is ``360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2 - D1)``.

February is not rewritten to the 30th. A known consequence of rule 2 is that
30 January to 31 January counts as 0 days.

``ACT/ACT`` is ICMA actual/actual, which is the bond-market convention (it is
not the ISDA year-splitting convention). The accrued fraction of a coupon
period is actual days in the measured span divided by actual days in the
enclosing coupon period. A full coupon period has year fraction
``1 / frequency``.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

DayCount = Literal["30/360", "ACT/ACT"]
DAY_COUNTS: tuple[DayCount, ...] = ("30/360", "ACT/ACT")


def parse_day_count(value: str) -> DayCount:
    """Narrow a stored string to a supported convention, or raise."""
    if value == "30/360":
        return "30/360"
    if value == "ACT/ACT":
        return "ACT/ACT"
    raise ValueError(f"unknown day-count convention: {value}")


def day_count_days(start: date, end: date, convention: DayCount) -> int:
    """Day-count numerator from ``start`` to ``end``.

    The start date is excluded and the end date is included, matching
    ``(end - start).days`` for ACT/ACT.
    """
    if end < start:
        raise ValueError("end date precedes start date")
    if convention == "30/360":
        return _thirty_360_us_days(start, end)
    if convention == "ACT/ACT":
        return (end - start).days
    raise ValueError(f"unknown day-count convention: {convention}")


def period_fraction(
    start: date,
    end: date,
    period_start: date,
    period_end: date,
    convention: DayCount,
) -> float:
    """Fraction of ``[period_start, period_end]`` covered by ``[start, end]``.

    ``period_start <= start <= end <= period_end`` is required. The denominator
    is the day count of the whole coupon period under the same convention, so
    a regular 30/360 semi-annual period is ``180 / 180``.
    """
    if start < period_start or end > period_end or end < start:
        raise ValueError("measured span is not inside the coupon period")
    denominator = day_count_days(period_start, period_end, convention)
    if denominator <= 0:
        raise ValueError("coupon period has non-positive day-count length")
    return day_count_days(start, end, convention) / denominator


def year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction of ``[start, end]``.

    30/360 divides the day count by 360. ACT/ACT ICMA divides the period
    fraction by the coupon frequency, so a full regular period equals
    ``1 / frequency``.
    """
    if convention == "30/360":
        return day_count_days(start, end, convention) / 360.0
    if convention == "ACT/ACT":
        if period_start is None or period_end is None or frequency is None:
            raise ValueError("ACT/ACT ICMA year fraction needs the coupon period and frequency")
        if frequency <= 0:
            raise ValueError("frequency must be positive")
        return period_fraction(start, end, period_start, period_end, convention) / frequency
    raise ValueError(f"unknown day-count convention: {convention}")


def _thirty_360_us_days(start: date, end: date) -> int:
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
