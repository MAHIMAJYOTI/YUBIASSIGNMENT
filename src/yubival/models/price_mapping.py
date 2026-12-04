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
price floor of 0. An infinite, or impossibly negative, lower spread maps to
an unbounded upper price.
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
