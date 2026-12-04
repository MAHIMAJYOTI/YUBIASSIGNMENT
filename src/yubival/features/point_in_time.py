"""Point-in-time features for (bond, as-of date) pairs.

Every market-derived feature for as-of date ``d`` is computed from observed
trade spreads with ``trade_date < d``. Trades on ``d`` itself are excluded,
because a valuation struck on ``d`` cannot see that day's tape before it
closes. Static terms (rating, sector, coupon, maturity) are contract data
known at issue.

Notation for a bond ``i`` on ``d``: ``x = log(1 + T)`` with ``T`` the
remaining tenor in years, and ``r(i)`` the rating.

Tenor slope. For each rating, ``b_r`` is the OLS slope of observed spread on
``x`` over every past trade (expanding window, ``trade_date < d``):

    b_r = sum (x - xbar)(s - sbar) / sum (x - xbar)^2.

Below ``slope_min_trades`` trades, or with no tenor dispersion, ``b_r = 0``.

Comparables. On the comparable window, each other bond ``j`` contributes the
median of its tenor-neutral spreads ``s - b_r x`` (the median damps single
fat-finger prints) with weight ``n_j``, its trade count. The comparable
spread re-applies the target's own tenor:

    comp_i = sum_{j in G, j != i} n_j m_j / sum_{j in G, j != i} n_j + b_r x_i,

with ``G`` the bond's issuer (issuer comparable) or its sector x rating
cell (sector comparable). An issuer has one sector and one rating, so the
issuer's other bonds are a subset of the sector x rating cell, and
``n_comparables`` is the sector x rating count.

Missing values stay NaN, with a ``has_*`` indicator next to them. Nothing is
filled from later data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

ID_COLUMNS: tuple[str, ...] = ("bond_id", "issuer_id", "as_of")
CATEGORICAL_COLUMNS: tuple[str, ...] = ("rating", "sector", "seniority")
FEATURE_COLUMNS: tuple[str, ...] = (
    "rating_ord",
    "sector_code",
    "seniority_code",
    "coupon",
    "frequency",
    "tenor_years",
    "callable",
    "liquidity_bucket",
    "n_trades_30d",
    "n_trades_90d",
    "last_spread_bps",
    "last_trade_age_days",
    "has_last_trade",
    "sw_spread_30d_bps",
    "has_sw_spread_30d",
    "tenor_slope_bps",
    "issuer_comp_spread_bps",
    "issuer_comp_n",
    "has_issuer_comp",
    "sector_rating_comp_spread_bps",
    "n_comparables",
    "has_sector_rating_comp",
)
LABEL_COLUMN: str = "target_spread_bps"


class _Static:
    """Per-bond arrays aligned with the bond frame's row order."""

    def __init__(self, bonds: pd.DataFrame, config: Config) -> None:
        self.bond_ids: list[str] = [str(b) for b in bonds["bond_id"]]
        if len(set(self.bond_ids)) != len(self.bond_ids):
            raise ValueError("bond_id must be unique")
        self.index = {bond_id: i for i, bond_id in enumerate(self.bond_ids)}
        self.issuer_ids: list[str] = [str(v) for v in bonds["issuer_id"]]
        issuers = sorted(set(self.issuer_ids))
        issuer_code = {issuer: k for k, issuer in enumerate(issuers)}
        self.issuer = np.array([issuer_code[v] for v in self.issuer_ids], dtype=np.int64)
        self.n_issuers = len(issuers)
        self.rating_labels = [str(v) for v in bonds["rating"]]
        self.sector_labels = [str(v) for v in bonds["sector"]]
        self.seniority_labels = [str(v) for v in bonds["seniority"]]
        self.rating = _codes(self.rating_labels, config.ratings, "rating")
        self.sector = _codes(self.sector_labels, config.sectors, "sector")
        self.seniority = _codes(self.seniority_labels, config.seniorities, "seniority")
        self.n_ratings = len(config.ratings)
        self.cell = self.sector * self.n_ratings + self.rating
        self.n_cells = len(config.sectors) * self.n_ratings
        self.coupon = bonds["coupon"].to_numpy(dtype=np.float64)
        self.frequency = bonds["frequency"].to_numpy(dtype=np.float64)
        self.callable = bonds["callable"].to_numpy(dtype=bool).astype(np.float64)
        self.issue = np.array([d.toordinal() for d in bonds["issue_date"]], dtype=np.int64)
        self.maturity = np.array([d.toordinal() for d in bonds["maturity_date"]], dtype=np.int64)


class _Tape:
    """Observed trade spreads sorted by date, as arrays."""

    def __init__(self, spreads: pd.DataFrame, static: _Static) -> None:
        unknown = set(spreads["bond_id"]) - set(static.index)
        if unknown:
            raise ValueError(f"trade spreads reference unknown bonds: {sorted(unknown)[:5]}")
        ordinal = np.array([d.toordinal() for d in spreads["trade_date"]], dtype=np.int64)
        trade_id = spreads["trade_id"].to_numpy(dtype=np.int64)
        order = np.lexsort((trade_id, ordinal))
        self.date = ordinal[order]
        self.bond = np.array([static.index[str(b)] for b in spreads["bond_id"]], dtype=np.int64)[
            order
        ]
        self.spread = spreads["spread_bps"].to_numpy(dtype=np.float64)[order]
        self.size = spreads["size"].to_numpy(dtype=np.float64)[order]
        self.x = np.log1p(spreads["tenor_years"].to_numpy(dtype=np.float64))[order]
        self.rating = static.rating[self.bond]

    def end(self, day: int) -> int:
        """Number of trades strictly before ordinal ``day``."""
        return int(np.searchsorted(self.date, day, side="left"))


QUERY_COLUMNS: tuple[str, ...] = (
    "issuer_id",
    "rating",
    "sector",
    "seniority",
    "coupon",
    "frequency",
    "callable",
    "maturity_date",
    "as_of",
)


def build_features(
    bonds: pd.DataFrame,
    spreads: pd.DataFrame,
    as_of_dates: Sequence[date],
    config: Config,
) -> pd.DataFrame:
    """Features for every bond alive on each as-of date.

    A bond is alive on ``d`` when ``issue_date <= d < maturity_date``, the
    same rule the generator uses for ground truth. Rows are ordered by as-of
    date, then by the bond frame's row order.
    """
    engine = FeatureEngine(bonds, spreads, config)
    blocks = [engine.market_frame(day) for day in sorted(set(as_of_dates))]
    if not blocks:
        return _empty_frame()
    return pd.concat(blocks, ignore_index=True)


class FeatureEngine:
    """Point-in-time features against one trade tape, reusable across calls.

    ``market_frame(d)`` gives the rows :func:`build_features` produces.
    ``query(bonds)`` values bonds described only by their static terms (they
    need not be in the tape's bond universe), each on its own ``as_of``. A
    query row with a ``bond_id`` known to the tape uses that bond's own trade
    history, and the bond is left out of its own comparables, exactly as in
    ``market_frame``. Any other query row is a bond with no trade history
    whose comparables use every tape bond in its issuer and sector x rating
    cell. Per-date aggregates are cached, so repeated queries on a date only
    pay for the per-bond assembly.
    """

    def __init__(
        self, bonds: pd.DataFrame, spreads: pd.DataFrame, config: Config, cache_size: int = 64
    ) -> None:
        self.config = config
        self._static = _Static(bonds, config)
        self._tape = _Tape(spreads, self._static)
        self._issuer_code = {
            issuer: int(code)
            for issuer, code in zip(self._static.issuer_ids, self._static.issuer, strict=True)
        }
        self._cache: dict[int, _DayState] = {}
        self._cache_size = cache_size

    @property
    def bond_ids(self) -> list[str]:
        return self._static.bond_ids

    def market_frame(self, day: date) -> pd.DataFrame:
        return _features_on(day, self._static, self._state(day), self.config)

    def query(self, queries: pd.DataFrame) -> pd.DataFrame:
        """Feature rows for ``queries`` (columns ``QUERY_COLUMNS``, optional ``bond_id``)."""
        missing = [c for c in QUERY_COLUMNS if c not in queries.columns]
        if missing:
            raise ValueError(f"query is missing columns: {missing}")
        n = len(queries)
        cfg = self.config
        static = self._static
        rating = _codes([str(v) for v in queries["rating"]], cfg.ratings, "rating")
        sector = _codes([str(v) for v in queries["sector"]], cfg.sectors, "sector")
        seniority = _codes([str(v) for v in queries["seniority"]], cfg.seniorities, "seniority")
        cell = sector * static.n_ratings + rating
        issuer_ids = [str(v) for v in queries["issuer_id"]]
        issuer = np.array([self._issuer_code.get(v, -1) for v in issuer_ids], dtype=np.int64)
        raw_ids = queries["bond_id"] if "bond_id" in queries.columns else [None] * n
        own = np.array(
            [static.index.get(str(b), -1) if b is not None else -1 for b in raw_ids],
            dtype=np.int64,
        )
        as_of = [_as_date(v) for v in queries["as_of"]]
        day = np.array([d.toordinal() for d in as_of], dtype=np.int64)
        maturity = np.array([_as_date(v).toordinal() for v in queries["maturity_date"]])
        if bool((maturity <= day).any()):
            raise ValueError("maturity_date must be after as_of")
        tenor = (maturity - day) / cfg.tenor_basis_days
        x_target = np.log1p(tenor)

        columns = {
            name: np.full(n, np.nan)
            for name in (
                "n_trades_30d",
                "n_trades_90d",
                "last_spread_bps",
                "last_trade_age_days",
                "sw_spread_30d_bps",
                "tenor_slope_bps",
                "issuer_comp_spread_bps",
                "issuer_comp_n",
                "sector_rating_comp_spread_bps",
                "n_comparables",
            )
        }
        for d in np.unique(day).tolist():
            rows = np.flatnonzero(day == d)
            state = self._state(date.fromordinal(int(d)))
            slope = state.slope[rating[rows]]
            j = own[rows]
            has_own = j >= 0
            jj = np.where(has_own, j, 0)

            def own_value(
                values: FloatArray,
                fill: float,
                jj: IntArray = jj,
                has_own: NDArray[np.bool_] = has_own,
            ) -> FloatArray:
                return np.where(has_own, values[jj], fill)

            columns["n_trades_30d"][rows] = own_value(state.n_recent, 0.0)
            columns["n_trades_90d"][rows] = own_value(state.n_activity, 0.0)
            columns["last_spread_bps"][rows] = own_value(state.last_spread, np.nan)
            columns["last_trade_age_days"][rows] = own_value(state.last_age, np.nan)
            columns["sw_spread_30d_bps"][rows] = own_value(state.sw_spread, np.nan)
            columns["tenor_slope_bps"][rows] = slope
            own_weighted = own_value(state.own_weighted, 0.0)
            own_counts = own_value(state.counts, 0.0)

            known_issuer = issuer[rows] >= 0
            same_issuer = has_own & known_issuer & (static.issuer[jj] == issuer[rows])
            gi = np.where(known_issuer, issuer[rows], 0)
            issuer_w = np.where(known_issuer, state.issuer_weighted[gi], 0.0)
            issuer_n = np.where(known_issuer, state.issuer_counts[gi], 0.0)
            spread, count = _exclude_own(
                issuer_w, issuer_n, own_weighted, own_counts, same_issuer, slope, x_target[rows]
            )
            columns["issuer_comp_spread_bps"][rows] = spread
            columns["issuer_comp_n"][rows] = count

            same_cell = has_own & (static.cell[jj] == cell[rows])
            spread, count = _exclude_own(
                state.cell_weighted[cell[rows]],
                state.cell_counts[cell[rows]],
                own_weighted,
                own_counts,
                same_cell,
                slope,
                x_target[rows],
            )
            columns["sector_rating_comp_spread_bps"][rows] = spread
            columns["n_comparables"][rows] = count

        n_activity = columns["n_trades_90d"]
        return pd.DataFrame(
            {
                "bond_id": [
                    str(b) if b is not None else f"query-{k}" for k, b in enumerate(raw_ids)
                ],
                "issuer_id": issuer_ids,
                "as_of": pd.Series(as_of, dtype=object),
                "rating": [str(v) for v in queries["rating"]],
                "sector": [str(v) for v in queries["sector"]],
                "seniority": [str(v) for v in queries["seniority"]],
                "rating_ord": rating,
                "sector_code": sector,
                "seniority_code": seniority,
                "coupon": queries["coupon"].to_numpy(dtype=np.float64),
                "frequency": queries["frequency"].to_numpy(dtype=np.float64),
                "tenor_years": tenor,
                "callable": queries["callable"].to_numpy(dtype=bool).astype(np.float64),
                "liquidity_bucket": liquidity_bucket(n_activity, cfg),
                "n_trades_30d": columns["n_trades_30d"],
                "n_trades_90d": n_activity,
                "last_spread_bps": columns["last_spread_bps"],
                "last_trade_age_days": columns["last_trade_age_days"],
                "has_last_trade": np.isfinite(columns["last_spread_bps"]).astype(np.float64),
                "sw_spread_30d_bps": columns["sw_spread_30d_bps"],
                "has_sw_spread_30d": np.isfinite(columns["sw_spread_30d_bps"]).astype(np.float64),
                "tenor_slope_bps": columns["tenor_slope_bps"],
                "issuer_comp_spread_bps": columns["issuer_comp_spread_bps"],
                "issuer_comp_n": columns["issuer_comp_n"],
                "has_issuer_comp": np.isfinite(columns["issuer_comp_spread_bps"]).astype(
                    np.float64
                ),
                "sector_rating_comp_spread_bps": columns["sector_rating_comp_spread_bps"],
                "n_comparables": columns["n_comparables"],
                "has_sector_rating_comp": np.isfinite(
                    columns["sector_rating_comp_spread_bps"]
                ).astype(np.float64),
            },
            index=queries.index,
        )

    def _state(self, day: date) -> _DayState:
        key = day.toordinal()
        state = self._cache.get(key)
        if state is None:
            state = _day_state(day, self._static, self._tape, self.config)
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = state
        return state


def liquidity_bucket(n_trades: IntArray | FloatArray, config: Config) -> IntArray:
    """Bucket index from the trade count in the activity window."""
    edges = np.asarray(config.liquidity_bucket_edges, dtype=np.float64)
    return np.searchsorted(edges, np.asarray(n_trades, dtype=np.float64), side="right").astype(
        np.int64
    )


@dataclass(frozen=True)
class _DayState:
    """Tape aggregates for one as-of date, indexed by tape bond or group."""

    slope: FloatArray
    last_spread: FloatArray
    last_age: FloatArray
    n_recent: FloatArray
    sw_spread: FloatArray
    n_activity: FloatArray
    medians: FloatArray
    counts: FloatArray
    own_weighted: FloatArray
    issuer_weighted: FloatArray
    issuer_counts: FloatArray
    cell_weighted: FloatArray
    cell_counts: FloatArray


def _day_state(day: date, static: _Static, tape: _Tape, config: Config) -> _DayState:
    d = day.toordinal()
    n_bonds = len(static.bond_ids)
    end = tape.end(d)
    slope = _tenor_slopes(tape, end, static.n_ratings, config.slope_min_trades)

    last_spread = np.full(n_bonds, np.nan)
    last_age = np.full(n_bonds, np.nan)
    if end > 0:
        reversed_bonds = tape.bond[:end][::-1]
        seen, first = np.unique(reversed_bonds, return_index=True)
        position = end - 1 - first
        last_spread[seen] = tape.spread[position]
        last_age[seen] = d - tape.date[position]

    start_recent = tape.end(d - config.recent_window_days)
    recent = slice(start_recent, end)
    n_recent = np.bincount(tape.bond[recent], minlength=n_bonds).astype(np.float64)
    size_sum = np.bincount(tape.bond[recent], weights=tape.size[recent], minlength=n_bonds)
    weighted = np.bincount(
        tape.bond[recent], weights=tape.size[recent] * tape.spread[recent], minlength=n_bonds
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        sw_spread = np.where(size_sum > 0.0, weighted / size_sum, np.nan)

    start_activity = tape.end(d - config.activity_window_days)
    n_activity = np.bincount(tape.bond[start_activity:end], minlength=n_bonds).astype(np.float64)

    start_comp = tape.end(d - config.comparable_window_days)
    medians, counts = _bond_medians(tape, start_comp, end, slope, n_bonds)
    own_weighted = np.where(counts > 0.0, counts * np.nan_to_num(medians), 0.0)
    return _DayState(
        slope=slope,
        last_spread=last_spread,
        last_age=last_age,
        n_recent=n_recent,
        sw_spread=sw_spread,
        n_activity=n_activity,
        medians=medians,
        counts=counts,
        own_weighted=own_weighted,
        issuer_weighted=_group_sum(static.issuer, own_weighted, static.n_issuers),
        issuer_counts=_group_sum(static.issuer, counts, static.n_issuers),
        cell_weighted=_group_sum(static.cell, own_weighted, static.n_cells),
        cell_counts=_group_sum(static.cell, counts, static.n_cells),
    )


def _group_sum(group: IntArray, values: FloatArray, n_groups: int) -> FloatArray:
    return np.bincount(group, weights=values, minlength=n_groups).astype(np.float64)


def _features_on(day: date, static: _Static, state: _DayState, config: Config) -> pd.DataFrame:
    d = day.toordinal()
    alive = np.flatnonzero((static.issue <= d) & (static.maturity > d))
    tenor = (static.maturity - d) / config.tenor_basis_days
    x_target = np.log1p(np.maximum(tenor, 0.0))
    slope = state.slope
    last_spread, last_age = state.last_spread, state.last_age
    n_recent, sw_spread, n_activity = state.n_recent, state.sw_spread, state.n_activity
    issuer_spread, issuer_n = _leave_one_out(
        state.medians, state.counts, static.issuer, static.n_issuers, slope[static.rating], x_target
    )
    cell_spread, cell_n = _leave_one_out(
        state.medians, state.counts, static.cell, static.n_cells, slope[static.rating], x_target
    )

    frame = pd.DataFrame(
        {
            "bond_id": [static.bond_ids[i] for i in alive],
            "issuer_id": [static.issuer_ids[i] for i in alive],
            "as_of": pd.Series([day] * len(alive), dtype=object),
            "rating": [static.rating_labels[i] for i in alive],
            "sector": [static.sector_labels[i] for i in alive],
            "seniority": [static.seniority_labels[i] for i in alive],
            "rating_ord": static.rating[alive],
            "sector_code": static.sector[alive],
            "seniority_code": static.seniority[alive],
            "coupon": static.coupon[alive],
            "frequency": static.frequency[alive],
            "tenor_years": tenor[alive],
            "callable": static.callable[alive],
            "liquidity_bucket": liquidity_bucket(n_activity[alive], config),
            "n_trades_30d": n_recent[alive],
            "n_trades_90d": n_activity[alive],
            "last_spread_bps": last_spread[alive],
            "last_trade_age_days": last_age[alive],
            "has_last_trade": np.isfinite(last_spread[alive]).astype(np.float64),
            "sw_spread_30d_bps": sw_spread[alive],
            "has_sw_spread_30d": np.isfinite(sw_spread[alive]).astype(np.float64),
            "tenor_slope_bps": slope[static.rating[alive]],
            "issuer_comp_spread_bps": issuer_spread[alive],
            "issuer_comp_n": issuer_n[alive],
            "has_issuer_comp": np.isfinite(issuer_spread[alive]).astype(np.float64),
            "sector_rating_comp_spread_bps": cell_spread[alive],
            "n_comparables": cell_n[alive],
            "has_sector_rating_comp": np.isfinite(cell_spread[alive]).astype(np.float64),
        }
    )
    return frame


def _tenor_slopes(tape: _Tape, end: int, n_ratings: int, min_trades: int) -> FloatArray:
    rating = tape.rating[:end]
    x = tape.x[:end]
    s = tape.spread[:end]
    n = np.bincount(rating, minlength=n_ratings).astype(np.float64)
    sx = np.bincount(rating, weights=x, minlength=n_ratings)
    ss = np.bincount(rating, weights=s, minlength=n_ratings)
    sxx = np.bincount(rating, weights=x * x, minlength=n_ratings)
    sxs = np.bincount(rating, weights=x * s, minlength=n_ratings)
    slope = np.zeros(n_ratings)
    enough = n >= min_trades
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(enough, sxx - sx * sx / n, 0.0)
        cov = np.where(enough, sxs - sx * ss / n, 0.0)
        # Relative threshold: a variance at rounding level means no tenor spread.
        usable = enough & (var > 1e-12 * np.maximum(sxx, 1.0))
        slope[usable] = cov[usable] / var[usable]
    return slope


def _bond_medians(
    tape: _Tape, start: int, end: int, slope: FloatArray, n_bonds: int
) -> tuple[FloatArray, FloatArray]:
    medians = np.full(n_bonds, np.nan)
    counts = np.zeros(n_bonds)
    if end <= start:
        return medians, counts
    window = slice(start, end)
    neutral = tape.spread[window] - slope[tape.rating[window]] * tape.x[window]
    grouped = pd.Series(neutral).groupby(tape.bond[window], sort=True)
    median = grouped.median()
    count = grouped.size()
    index = median.index.to_numpy(dtype=np.int64)
    medians[index] = median.to_numpy(dtype=np.float64)
    counts[index] = count.reindex(median.index).to_numpy(dtype=np.float64)
    return medians, counts


def _leave_one_out(
    medians: FloatArray,
    counts: FloatArray,
    group: IntArray,
    n_groups: int,
    slope: FloatArray,
    x_target: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Count-weighted mean of other bonds' medians in the same group."""
    own_weighted = np.where(counts > 0.0, counts * np.nan_to_num(medians), 0.0)
    total_weighted = np.bincount(group, weights=own_weighted, minlength=n_groups)
    total_counts = np.bincount(group, weights=counts, minlength=n_groups)
    other_counts = total_counts[group] - counts
    other_weighted = total_weighted[group] - own_weighted
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.where(other_counts > 0.5, other_weighted / other_counts, np.nan)
    return spread + slope * x_target, np.round(other_counts)


def _exclude_own(
    total_weighted: FloatArray,
    total_counts: FloatArray,
    own_weighted: FloatArray,
    own_counts: FloatArray,
    exclude: NDArray[np.bool_],
    slope: FloatArray,
    x_target: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """:func:`_leave_one_out` for query rows; only rows in ``exclude`` drop their own bond."""
    other_counts = total_counts - np.where(exclude, own_counts, 0.0)
    other_weighted = total_weighted - np.where(exclude, own_weighted, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.where(other_counts > 0.5, other_weighted / other_counts, np.nan)
    return spread + slope * x_target, np.round(other_counts)


def _as_date(value: object) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, date):
        return value
    raise TypeError(f"expected a date, got {type(value).__name__}")


def _codes(labels: list[str], vocabulary: tuple[str, ...], name: str) -> IntArray:
    lookup = {label: k for k, label in enumerate(vocabulary)}
    bad = sorted(set(labels) - set(lookup))
    if bad:
        raise ValueError(f"unknown {name} values: {bad}")
    return np.array([lookup[label] for label in labels], dtype=np.int64)


def _empty_frame() -> pd.DataFrame:
    columns = list(ID_COLUMNS) + list(CATEGORICAL_COLUMNS) + list(FEATURE_COLUMNS)
    return pd.DataFrame({column: [] for column in columns})
