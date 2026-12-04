"""Cashflow grids for many (bond, settlement) pairs.

Coupon schedules are built once per bond and reused. Each row's accrual
state comes from :func:`accrual_state_from_schedule`, so batch prices agree
with the scalar pricer.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from yubival.pricing.daycount import DayCount, parse_day_count
from yubival.pricing.schedule import accrual_state_from_schedule, coupon_schedule
from yubival.pricing.vectorized import CashflowGrid, cashflow_grid


class BondBook:
    """Static terms keyed by ``bond_id``, with lazily built schedules."""

    def __init__(self, bonds: pd.DataFrame) -> None:
        self._records: dict[str, dict[str, object]] = {
            str(rec["bond_id"]): {str(k): v for k, v in rec.items()}
            for rec in bonds.to_dict("records")
        }
        self._schedules: dict[str, tuple[date, ...]] = {}
        self._day_counts: dict[str, DayCount] = {}

    def __contains__(self, bond_id: object) -> bool:
        return bond_id in self._records

    def maturity(self, bond_id: str) -> date:
        value = self._records[bond_id]["maturity_date"]
        if not isinstance(value, date):
            raise TypeError("maturity_date must be a date")
        return value

    def grid(self, bond_ids: Sequence[str], settlements: Sequence[date]) -> CashflowGrid:
        """Cashflow grid with one row per (bond, settlement) pair."""
        if len(bond_ids) != len(settlements):
            raise ValueError("bond_ids and settlements must have the same length")
        n = len(bond_ids)
        payment = np.empty(n)
        face = np.empty(n)
        n_remaining = np.empty(n, dtype=np.int64)
        remaining = np.empty(n)
        frequency = np.empty(n)
        for i, (bond_id, settlement) in enumerate(zip(bond_ids, settlements, strict=True)):
            rec = self._records.get(bond_id)
            if rec is None:
                raise ValueError(f"unknown bond: {bond_id}")
            state = accrual_state_from_schedule(
                self._schedule(bond_id, rec), self._day_count(bond_id, rec), settlement
            )
            freq = float(_number(rec["frequency"]))
            payment[i] = _number(rec["face"]) * _number(rec["coupon"]) / freq
            face[i] = _number(rec["face"])
            n_remaining[i] = state.n_remaining
            remaining[i] = state.remaining_fraction
            frequency[i] = freq
        return cashflow_grid(payment, face, n_remaining, remaining, frequency)

    def _schedule(self, bond_id: str, rec: dict[str, object]) -> tuple[date, ...]:
        schedule = self._schedules.get(bond_id)
        if schedule is None:
            maturity = rec["maturity_date"]
            issue = rec["issue_date"]
            if not isinstance(maturity, date) or not isinstance(issue, date):
                raise TypeError("issue_date and maturity_date must be dates")
            schedule = coupon_schedule(maturity, int(_number(rec["frequency"])), issue)
            self._schedules[bond_id] = schedule
        return schedule

    def _day_count(self, bond_id: str, rec: dict[str, object]) -> DayCount:
        convention = self._day_counts.get(bond_id)
        if convention is None:
            convention = parse_day_count(str(rec["day_count"]))
            self._day_counts[bond_id] = convention
        return convention


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return float(value)
