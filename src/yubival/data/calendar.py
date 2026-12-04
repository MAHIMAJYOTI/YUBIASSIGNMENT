"""Business-day calendar for the simulated tape.

"Business day" here means Monday-Friday. Exchange holidays are not removed.
That keeps the clock fully determined by the start date and the length in
the config, with no holiday table to drift.
"""

from __future__ import annotations

from datetime import date, timedelta


def first_cycle_date(start: date, step_months: int, month_offset: int, coupon_day: int) -> date:
    """First coupon date strictly after ``start`` on a regular month cycle.

    Cycle months are those with ``(month - 1) % step_months == month_offset``.
    ``coupon_day`` is not adjusted, so it has to be valid in every month.
    """
    if step_months < 1:
        raise ValueError("step_months must be positive")
    if not 0 <= month_offset < step_months:
        raise ValueError("month_offset must lie in [0, step_months)")
    if not 1 <= coupon_day <= 28:
        raise ValueError("coupon_day must lie in 1..28")
    year = start.year
    month = start.month
    for _ in range(step_months + 2):
        candidate = date(year, month, coupon_day)
        on_cycle = (month - 1) % step_months == month_offset
        if on_cycle and candidate > start:
            return candidate
        month += 1
        if month == 13:
            month = 1
            year += 1
    raise RuntimeError("failed to find a coupon cycle date")


def business_days(start: date, count: int) -> list[date]:
    """Return ``count`` weekdays beginning at ``start`` (inclusive)."""
    if count < 1:
        raise ValueError("count must be positive")
    if start.weekday() >= 5:
        raise ValueError("start must be a weekday")
    days: list[date] = []
    cursor = start
    while len(days) < count:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days
