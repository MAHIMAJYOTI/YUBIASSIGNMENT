"""Observed credit spreads implied by trade prints.

For a print of clean price ``C`` on date ``d`` the dirty price is
``C + AI(d)``. The yield-to-maturity ``y`` solves ``P(y) = C + AI(d)``, and the
observed spread is

    s_obs = y - r_f(T),    T = (maturity - d) / tenor_basis_days,

where ``r_f`` is the published Nelson-Siegel risk-free curve on ``d``. Both
inputs are known on the trade date, so ``s_obs`` is a market observable.
Print noise, including fat-finger outliers, passes straight through. The
simulation's ``is_outlier`` label is never read here.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from yubival.config import Config
from yubival.data.curves import nelson_siegel
from yubival.pricing.batch import BondBook
from yubival.pricing.vectorized import yields_from_dirty

BPS_PER_UNIT: float = 1e4

SPREAD_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "bond_id",
    "trade_date",
    "size",
    "clean_price",
    "tenor_years",
    "rf_yield",
    "ytm",
    "spread_bps",
)


def risk_free_yields(
    curves: pd.DataFrame,
    days: Sequence[date],
    tenor_years: np.ndarray,
) -> np.ndarray:
    """Risk-free yield at each tenor on the curve published for each day."""
    published = {
        rec["date"]: (
            float(rec["beta0"]),
            float(rec["beta1"]),
            float(rec["beta2"]),
            float(rec["tau"]),
        )
        for rec in curves.to_dict("records")
    }
    beta = np.empty((len(days), 4))
    for i, day in enumerate(days):
        params = published.get(day)
        if params is None:
            raise ValueError(f"no risk-free curve published on {day}")
        beta[i] = params
    return nelson_siegel(tenor_years, beta[:, 0], beta[:, 1], beta[:, 2], beta[:, 3])


def observed_trade_spreads(
    bonds: pd.DataFrame,
    trades: pd.DataFrame,
    curves: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """One row per print with a solvable yield, sorted by date then trade id.

    Prints whose price has no yield in the solver's range are dropped; they
    carry no usable spread information.
    """
    if trades.empty:
        return pd.DataFrame({column: [] for column in SPREAD_COLUMNS})
    book = BondBook(bonds)
    bond_ids = [str(b) for b in trades["bond_id"]]
    unknown = sorted({b for b in bond_ids if b not in book})
    if unknown:
        raise ValueError(f"trades reference unknown bonds: {unknown[:5]}")
    trade_dates = list(trades["trade_date"])
    grid = book.grid(bond_ids, trade_dates)
    clean = trades["clean_price"].to_numpy(dtype=np.float64)
    ytm = yields_from_dirty(grid, clean + grid.accrued)
    tenor = np.array(
        [
            (book.maturity(b) - d).days / config.tenor_basis_days
            for b, d in zip(bond_ids, trade_dates, strict=True)
        ]
    )
    rf = risk_free_yields(curves, trade_dates, tenor)
    frame = pd.DataFrame(
        {
            "trade_id": trades["trade_id"].to_numpy(dtype=np.int64),
            "bond_id": bond_ids,
            "trade_date": pd.Series(trade_dates, dtype=object),
            "size": trades["size"].to_numpy(dtype=np.float64),
            "clean_price": clean,
            "tenor_years": tenor,
            "rf_yield": rf,
            "ytm": ytm,
            "spread_bps": (ytm - rf) * BPS_PER_UNIT,
        }
    )
    frame = frame[np.isfinite(frame["spread_bps"].to_numpy())]
    ordinal = np.array([day.toordinal() for day in frame["trade_date"]], dtype=np.int64)
    order = np.lexsort((frame["trade_id"].to_numpy(), ordinal))
    ordered: pd.DataFrame = frame.iloc[order].reset_index(drop=True)
    return ordered
