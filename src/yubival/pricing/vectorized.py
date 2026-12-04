"""Array versions of the dirty price and yield solver.

Same conventions as :mod:`yubival.pricing.pricer`. Row ``i`` holds one
(bond, settlement) pair. Its cashflow ``k`` is paid ``e_ik = k + w_i``
coupon periods after settlement, so with ``R_i = 1 + y_i / f_i``

    P_i(y_i)   = sum_k a_ik * R_i^(-e_ik)
    dP_i/dy_i  = -sum_k (e_ik / f_i) * a_ik * R_i^(-e_ik - 1).

Unused grid cells carry ``a = 0`` and ``e = 0``, so they add nothing.

The yield solver is Newton's method inside a bracket that shrinks every
step. Because ``P`` is strictly decreasing in ``y``, a positive price gap
means the yield is too low, which moves the lower bracket up. A Newton step
that leaves the bracket is replaced by bisection, so each row converges.
Rows whose quoted price lies outside ``[P(upper), P(lower)]`` have no root
in the supported range and return NaN.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

YIELD_LOWER: float = -0.5
YIELD_UPPER: float = 10.0
INITIAL_YIELD: float = 0.05
PRICE_TOLERANCE: float = 1e-11
YIELD_TOLERANCE: float = 1e-15
MAX_ITERATIONS: int = 200


@dataclass(frozen=True)
class CashflowGrid:
    """Padded cashflow matrix for ``n`` (bond, settlement) rows."""

    exponents: FloatArray
    amounts: FloatArray
    frequency: FloatArray
    accrued: FloatArray

    @property
    def n_rows(self) -> int:
        return int(self.frequency.shape[0])


def cashflow_grid(
    coupon_payment: FloatArray,
    face: FloatArray,
    n_remaining: IntArray,
    remaining_fraction: FloatArray,
    frequency: FloatArray,
) -> CashflowGrid:
    """Build the grid from per-row accrual state.

    ``coupon_payment`` is ``face * coupon / frequency``. Accrued interest is
    ``coupon_payment * (1 - remaining_fraction)``, matching the scalar pricer.
    """
    n = int(coupon_payment.shape[0])
    if n == 0:
        empty = np.zeros((0, 1), dtype=np.float64)
        return CashflowGrid(empty, empty, np.zeros(0), np.zeros(0))
    if bool(np.any(n_remaining < 1)):
        raise ValueError("every row needs at least one remaining cashflow")
    width = int(n_remaining.max())
    k = np.arange(width, dtype=np.float64)[None, :]
    live = k < n_remaining[:, None]
    exponents = np.where(live, k + remaining_fraction[:, None], 0.0)
    amounts = np.where(live, coupon_payment[:, None], 0.0)
    last = n_remaining - 1
    amounts[np.arange(n), last] += face
    accrued = coupon_payment * (1.0 - remaining_fraction)
    return CashflowGrid(
        exponents=exponents.astype(np.float64),
        amounts=amounts.astype(np.float64),
        frequency=frequency.astype(np.float64),
        accrued=accrued.astype(np.float64),
    )


def dirty_prices(grid: CashflowGrid, ytm: FloatArray) -> FloatArray:
    """Dirty price of each row at its own yield."""
    price, _slope = _price_and_slope(grid, ytm)
    return price


def yields_from_dirty(grid: CashflowGrid, dirty: FloatArray) -> FloatArray:
    """Yield per row matching ``dirty``. NaN where no root lies in range."""
    n = grid.n_rows
    target = np.asarray(dirty, dtype=np.float64)
    lower = np.full(n, YIELD_LOWER)
    upper = np.full(n, YIELD_UPPER)
    price_low, _ = _price_and_slope(grid, lower)
    price_high, _ = _price_and_slope(grid, upper)
    solvable = np.isfinite(target) & (target > 0.0) & (price_low >= target) & (price_high <= target)
    ytm = np.clip(np.full(n, INITIAL_YIELD), lower, upper)
    done = ~solvable
    for _ in range(MAX_ITERATIONS):
        if bool(done.all()):
            break
        price, slope = _price_and_slope(grid, ytm)
        gap = price - target
        lower = np.where(gap > 0.0, ytm, lower)
        upper = np.where(gap < 0.0, ytm, upper)
        converged = (np.abs(gap) <= PRICE_TOLERANCE) | (upper - lower <= YIELD_TOLERANCE)
        done = done | converged
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = ytm - gap / slope
        inside = np.isfinite(newton) & (newton > lower) & (newton < upper)
        stepped = np.where(inside, newton, 0.5 * (lower + upper))
        ytm = np.where(done, ytm, stepped)
    return np.where(solvable, ytm, np.nan)


def _price_and_slope(grid: CashflowGrid, ytm: FloatArray) -> tuple[FloatArray, FloatArray]:
    rate = np.asarray(ytm, dtype=np.float64) / grid.frequency
    log_base = np.log1p(rate)[:, None]
    discount = np.exp(-grid.exponents * log_base)
    present = grid.amounts * discount
    times = grid.exponents / grid.frequency[:, None]
    price = _row_sums(present)
    slope = -_row_sums(times * present) / (1.0 + rate)
    return price, slope


def _row_sums(matrix: FloatArray) -> FloatArray:
    """Left-to-right row sums.

    ``ndarray.sum`` uses pairwise summation whose grouping depends on the
    padded width, i.e. on the longest bond in the batch. Summing columns in
    order makes each row's result independent of the other rows, because
    adding the trailing zero padding is exact.
    """
    total = np.zeros(matrix.shape[0], dtype=np.float64)
    for column in range(matrix.shape[1]):
        total = total + matrix[:, column]
    return total
