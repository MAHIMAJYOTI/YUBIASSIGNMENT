"""Yield, price, accrued interest, and DV01.

Prices are quoted per ``face`` of notional (100 means percent of par). The
yield is the annual nominal rate compounded at the coupon frequency: the
discount per coupon period is ``1 / (1 + y / f)``.

On a coupon date, with ``w = 1`` periods until the next coupon and ``n``
coupons remaining, the dirty price is

    P = sum_{k=1..n} (c / f) / (1 + y / f)^k  +  face / (1 + y / f)^n

where ``c`` is the annual coupon amount, ``face * coupon``. If ``c / face = y``
this sum is exactly ``face`` (the standard annuity identity), so a bond
priced at a yield equal to its coupon is at par and, because settlement is a
coupon date, accrued interest is zero.

Between coupon dates the next coupon is discounted for ``w`` periods, then
``w + 1``, ..., with ``w = 1 - elapsed`` and ``elapsed`` the day-count
fraction of the current period. Accrued interest is ``(c / f) * elapsed``,
and the clean price is dirty minus accrued.

Modified duration and DV01 are the analytic derivatives of the dirty price.
With ``R = 1 + y / f`` and cashflow ``k`` paid at ``t_k`` years,

    dPV_k / dy = -t_k * PV_k / R
    DV01 = -(dP/dy) * 1e-4
    modified duration = -(1/P) dP/dy = DV01 / (P * 1e-4).

DV01 is therefore positive for a long bond with positive cashflows. The yield
solver is Brent's method on ``dirty(y) - target``, which has a unique root
because every cashflow discount factor is strictly decreasing in ``y`` for
``y > -f``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from scipy.optimize import brentq

from yubival.pricing.daycount import DayCount
from yubival.pricing.schedule import AccrualState, accrual_state, coupon_schedule

# Search grid for the Brent bracket. Points sit strictly above ``-frequency``
# for every supported frequency, and run high enough that a short zero's
# price has fallen below any positive quote.
_YIELD_GRID: tuple[float, ...] = (
    -0.90,
    -0.50,
    -0.20,
    -0.10,
    -0.05,
    -0.02,
    0.0,
    0.02,
    0.05,
    0.10,
    0.25,
    0.50,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    64.0,
)
_YIELD_XTOL: float = 1e-14
_YIELD_RTOL: float = 1e-12


@dataclass(frozen=True)
class BondTerms:
    """Contract terms the pricer needs. Callable is not a pricing input.

    The engine prices every bond to maturity. A call schedule would change
    the yield definition (yield-to-call or OAS) and is deliberately not
    implied by the ``callable`` flag on the tape; that flag is a feature for
    the spread model, not an exercise decision.
    """

    coupon: float
    maturity: date
    frequency: int
    day_count: DayCount
    dated_date: date
    face: float = 100.0

    def __post_init__(self) -> None:
        if self.frequency not in (1, 2, 4):
            raise ValueError("frequency must be 1, 2, or 4")
        if self.day_count not in ("30/360", "ACT/ACT"):
            raise ValueError(f"unsupported day count: {self.day_count}")
        if self.face <= 0.0:
            raise ValueError("face must be positive")
        if self.coupon < 0.0:
            raise ValueError("coupon must be non-negative")
        if not math.isfinite(self.coupon) or not math.isfinite(self.face):
            raise ValueError("coupon and face must be finite")
        # Rejects irregular stubs and a dated date on or after maturity.
        coupon_schedule(self.maturity, self.frequency, self.dated_date)


@dataclass(frozen=True)
class PriceResult:
    """Dirty and clean price, accrued interest, and analytic risk."""

    dirty: float
    clean: float
    accrued: float
    ytm: float
    modified_duration: float
    dv01: float


def accrued_interest(terms: BondTerms, settlement: date) -> float:
    """Accrued interest per ``terms.face`` on ``settlement``.

    Equals the upcoming coupon times the elapsed day-count fraction of the
    current period. Zero on a coupon date and for a zero-coupon bond.
    """
    state = _state(terms, settlement)
    return _coupon_payment(terms) * state.elapsed_fraction


def dirty_price_from_yield(terms: BondTerms, settlement: date, ytm: float) -> float:
    """Dirty price implied by the yield ``ytm``."""
    dirty, _neg_dpdy = _dirty_and_derivative(terms, settlement, ytm)
    return dirty


def clean_price_from_yield(terms: BondTerms, settlement: date, ytm: float) -> float:
    """Clean price, i.e. dirty price minus accrued interest."""
    return dirty_price_from_yield(terms, settlement, ytm) - accrued_interest(terms, settlement)


def modified_duration(terms: BondTerms, settlement: date, ytm: float) -> float:
    """Modified duration in years, ``-(1/P) dP/dy``, with ``P`` the dirty price."""
    dirty, neg_dpdy = _dirty_and_derivative(terms, settlement, ytm)
    return neg_dpdy / dirty


def dv01(terms: BondTerms, settlement: date, ytm: float) -> float:
    """Absolute dirty-price increase for a one basis-point *decline* in yield.

    ``DV01 = -(dP/dy) * 1e-4``. The sign is positive for a long bond, matching
    the usual positive DV01 quote.
    """
    _dirty, neg_dpdy = _dirty_and_derivative(terms, settlement, ytm)
    return neg_dpdy * 1e-4


def price_from_yield(terms: BondTerms, settlement: date, ytm: float) -> PriceResult:
    """Price and risk from one pass over the remaining cashflows."""
    dirty, neg_dpdy = _dirty_and_derivative(terms, settlement, ytm)
    accrued = accrued_interest(terms, settlement)
    return PriceResult(
        dirty=dirty,
        clean=dirty - accrued,
        accrued=accrued,
        ytm=ytm,
        modified_duration=neg_dpdy / dirty,
        dv01=neg_dpdy * 1e-4,
    )


def yield_from_dirty_price(terms: BondTerms, settlement: date, dirty_price: float) -> float:
    """Yield whose dirty price matches ``dirty_price``, solved by Brent's method."""
    if not math.isfinite(dirty_price) or dirty_price <= 0.0:
        raise ValueError("dirty price must be finite and positive")

    def gap(ytm: float) -> float:
        return dirty_price_from_yield(terms, settlement, ytm) - dirty_price

    return _solve_yield(gap, terms.frequency)


def yield_from_clean_price(terms: BondTerms, settlement: date, clean_price: float) -> float:
    """Yield matching a clean price. Accrued interest does not depend on yield."""
    if not math.isfinite(clean_price):
        raise ValueError("clean price must be finite")
    return yield_from_dirty_price(
        terms, settlement, clean_price + accrued_interest(terms, settlement)
    )


def _coupon_payment(terms: BondTerms) -> float:
    return terms.face * terms.coupon / float(terms.frequency)


def _state(terms: BondTerms, settlement: date) -> AccrualState:
    return accrual_state(
        terms.maturity,
        terms.frequency,
        terms.dated_date,
        terms.day_count,
        settlement,
    )


def _cashflows(terms: BondTerms, state: AccrualState) -> list[tuple[float, float]]:
    """Remaining flows as ``(exponent in coupon periods, amount)``."""
    payment = _coupon_payment(terms)
    flows: list[tuple[float, float]] = []
    last = state.n_remaining - 1
    for k in range(state.n_remaining):
        amount = payment + terms.face if k == last else payment
        flows.append((float(k) + state.remaining_fraction, amount))
    return flows


def _dirty_and_derivative(terms: BondTerms, settlement: date, ytm: float) -> tuple[float, float]:
    """Return ``(dirty price, -dP/dy)``.

    ``-dP/dy`` is positive when the position is long.
    """
    if not math.isfinite(ytm):
        raise ValueError("yield must be finite")
    period_rate = ytm / float(terms.frequency)
    if period_rate <= -1.0:
        raise ValueError(
            f"yield {ytm} is at or below {-terms.frequency}, so a discount factor is undefined"
        )
    discount_base = 1.0 + period_rate
    dirty = 0.0
    time_weighted = 0.0
    for exponent, amount in _cashflows(terms, _state(terms, settlement)):
        present = amount / discount_base**exponent
        dirty += present
        time_years = exponent / float(terms.frequency)
        time_weighted += time_years * present
    if dirty <= 0.0 or not math.isfinite(dirty):
        raise ValueError("dirty price is not a positive finite number")
    neg_dpdy = time_weighted / discount_base
    return dirty, neg_dpdy


def _solve_yield(gap: Callable[[float], float], frequency: int) -> float:
    finite: list[tuple[float, float]] = []
    for ytm in _YIELD_GRID:
        if ytm <= -float(frequency):
            continue
        value = gap(ytm)
        if not math.isfinite(value):
            continue
        if value == 0.0:
            return ytm
        finite.append((ytm, value))
    if len(finite) < 2:
        raise ValueError("yield search did not produce a finite bracket")
    for (left, gap_left), (right, gap_right) in itertools.pairwise(finite):
        if gap_left > 0.0 and gap_right < 0.0:
            root = brentq(gap, left, right, xtol=_YIELD_XTOL, rtol=_YIELD_RTOL, maxiter=200)
            return float(root)
    if finite[0][1] < 0.0:
        raise ValueError("dirty price is above the model price at the lowest supported yield")
    raise ValueError("dirty price is below the model price at the highest supported yield")
