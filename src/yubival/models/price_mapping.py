"""Map spread estimates and intervals to clean prices.

For bond ``i`` valued on ``d``, ``y = r_f(T; d) + s / 10^4`` with ``r_f`` the
risk-free curve published for ``d``, and the clean price is
``P_dirty(y) - AI(d)``. The risk-free curve is treated as known at valuation
time (it is a liquid market), unlike the bond's own same-day prints.

The clean price is strictly decreasing in ``s`` (every discount factor
falls as the yield rises; accrued interest does not depend on yield), so
an interval maps endpoint-for-endpoint with the ends swapped:

    price_lower = P(s_upper),   price_upper = P(s_lower).

Coverage carries over exactly: ``s`` lies inside the spread interval iff
``P(s)`` lies inside the price interval. An infinite upper spread maps to a
price floor of 0. After :func:`project_spread_support`, lower spread bounds
are at least 0 bps, so the mapped price upper bound is finite for ordinary
finite lowers.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config
from yubival.features.trade_spreads import BPS_PER_UNIT, risk_free_yields
from yubival.pricing.batch import BondBook
from yubival.pricing.vectorized import CashflowGrid, dirty_prices

FloatArray = NDArray[np.float64]

# Credit spreads cannot be negative. The generator floors latent true spreads
# at ``Config.spread_floor`` (default 0), so labels in bps are always >= 0.
SPREAD_SUPPORT_FLOOR_BPS: float = 0.0


def project_spread_support(
    spreads: pd.DataFrame,
    levels: Sequence[int],
    floor_bps: float = SPREAD_SUPPORT_FLOOR_BPS,
) -> pd.DataFrame:
    """Project point and interval endpoints onto ``[floor_bps, +inf)``.

    Additive conformal corrections can push a lower endpoint below zero even
    though credit spreads have support ``[0, inf)``. True labels are always
    ``>= 0`` (generator floors at ``spread_floor``), so raising a negative
    lower bound to ``floor_bps`` only removes impossible values and cannot
    reduce coverage. The point estimate is floored the same way, then kept
    inside the narrowest band. Prices should be mapped from the projected
    spreads so ``price_upper`` comes from the clipped spread lower.
    """
    out = spreads.copy()
    point = np.maximum(out["spread_bps"].to_numpy(dtype=np.float64), floor_bps)
    narrow_lo: FloatArray | None = None
    narrow_hi: FloatArray | None = None
    # Narrowest nominal level is the smallest percentage (80 among 80/90/95).
    for level in sorted(levels):
        lo = np.maximum(out[f"lower_{level}"].to_numpy(dtype=np.float64), floor_bps)
        hi = np.maximum(out[f"upper_{level}"].to_numpy(dtype=np.float64), lo)
        out[f"lower_{level}"] = lo
        out[f"upper_{level}"] = hi
        if narrow_lo is None:
            narrow_lo, narrow_hi = lo, hi
    assert narrow_lo is not None and narrow_hi is not None
    out["spread_bps"] = np.clip(point, narrow_lo, narrow_hi)
    return out


def price_intervals(
    rows: pd.DataFrame,
    spreads: pd.DataFrame,
    bonds: pd.DataFrame,
    curves: pd.DataFrame,
    config: Config,
    curve_dates: Sequence[date] | None = None,
) -> pd.DataFrame:
    """Clean prices for the point and every interval endpoint in ``spreads``.

    Settlement is each row's ``as_of``. The risk-free curve is the one
    published on ``as_of`` unless ``curve_dates`` names another published
    date per row (e.g. the latest curve on or before a non-business day).
    """
    book = BondBook(bonds)
    bond_ids = [str(b) for b in rows["bond_id"]]
    as_of = list(rows["as_of"])
    grid = book.grid(bond_ids, as_of)
    rf = risk_free_yields(
        curves,
        as_of if curve_dates is None else curve_dates,
        rows["tenor_years"].to_numpy(dtype=np.float64),
    )

    def clean(spread_bps: FloatArray) -> FloatArray:
        return _clean_prices(grid, rf + spread_bps / BPS_PER_UNIT)

    out: dict[str, FloatArray] = {
        "price_point": clean(spreads["spread_bps"].to_numpy(dtype=np.float64)),
    }
    for level in config.coverage_levels():
        out[f"price_lower_{level}"] = clean(spreads[f"upper_{level}"].to_numpy(dtype=np.float64))
        out[f"price_upper_{level}"] = clean(spreads[f"lower_{level}"].to_numpy(dtype=np.float64))
    return pd.DataFrame(out, index=rows.index)


def _clean_prices(grid: CashflowGrid, ytm: FloatArray) -> FloatArray:
    floor = -grid.frequency
    unbounded_high = ~(ytm > floor) & ~np.isnan(ytm)
    zero = np.isposinf(ytm)
    finite = ~unbounded_high & ~zero
    price = np.empty_like(ytm)
    price[unbounded_high] = np.inf
    price[zero] = 0.0
    if bool(finite.any()):
        safe = np.where(finite, ytm, 0.0)
        clean = dirty_prices(grid, safe) - grid.accrued
        price[finite] = clean[finite]
    return price
