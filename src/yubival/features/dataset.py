"""Labelled feature rows split by time, plus an issuer-held-out test set.

As-of dates are every ``asof_stride_days``-th business day after
``asof_warmup_days``. Boundaries come from the business-day index:

    train        as_of <  D[train_end_fraction * N]
    calibration  D[train_end_fraction * N] <= as_of < D[cal_end_fraction * N]
    test         as_of >= D[cal_end_fraction * N]

With the default fractions (0.50 / 0.70) and the shock at 0.80, train and
calibration are pre-shock and the test window contains both regimes.

A seeded ``issuer_holdout_fraction`` of issuers is removed from train and
calibration entirely. Their test-window rows form ``issuer_holdout``; the
regular ``test`` set excludes them. The matrix baseline's training trades
are restricted the same way. Held-out issuers' prints still feed other
bonds' sector comparables, because that is public tape, not a label.

The label is the latent true spread on the as-of date in bps. It comes from
ground truth and is attached after features are built, so no feature can
read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from yubival.config import Config
from yubival.data.generator import MarketData
from yubival.features.point_in_time import LABEL_COLUMN, build_features
from yubival.features.trade_spreads import BPS_PER_UNIT, observed_trade_spreads


@dataclass(frozen=True)
class DatasetSplits:
    """Labelled rows per split and the trades the baseline may fit on."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    issuer_holdout: pd.DataFrame
    train_trades: pd.DataFrame
    trade_spreads: pd.DataFrame
    holdout_issuers: tuple[str, ...]
    train_end: date
    cal_end: date
    shock_date: date


def sample_as_of_dates(business_dates: list[date], config: Config) -> list[date]:
    """Every ``asof_stride_days``-th business day after the warm-up."""
    return business_dates[config.asof_warmup_days :: config.asof_stride_days]


def choose_holdout_issuers(issuer_ids: list[str], config: Config) -> tuple[str, ...]:
    """Seeded sample of issuers kept out of train and calibration."""
    issuers = sorted(set(issuer_ids))
    n_holdout = max(1, round(config.issuer_holdout_fraction * len(issuers)))
    rng = np.random.default_rng(config.seed + config.issuer_holdout_seed_offset)
    chosen = rng.choice(len(issuers), size=n_holdout, replace=False)
    return tuple(sorted(issuers[int(k)] for k in chosen))


def attach_labels(features: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    """Join the true spread on (as_of, bond_id). Every row must find a label."""
    truth = pd.DataFrame(
        {
            "as_of": ground_truth["date"],
            "bond_id": ground_truth["bond_id"],
            LABEL_COLUMN: ground_truth["true_spread"].to_numpy(dtype=np.float64) * BPS_PER_UNIT,
            "regime": ground_truth["regime"],
        }
    )
    labelled = features.merge(truth, on=["as_of", "bond_id"], how="left", validate="one_to_one")
    if bool(labelled[LABEL_COLUMN].isna().any()):
        raise ValueError("some feature rows have no ground-truth label")
    return labelled


def build_dataset(market: MarketData, config: Config) -> DatasetSplits:
    """Build features for sampled as-of dates and split them."""
    business_dates = list(market.curves["date"])
    n_days = len(business_dates)
    train_end = business_dates[int(n_days * config.train_end_fraction)]
    cal_end = business_dates[int(n_days * config.cal_end_fraction)]
    shock_date = business_dates[int(n_days * config.shock_fraction)]

    spreads = observed_trade_spreads(market.bonds, market.trades, market.curves, config)
    as_of = sample_as_of_dates(business_dates, config)
    features = build_features(market.bonds, spreads, as_of, config)
    rows = attach_labels(features, market.ground_truth)

    holdout = choose_holdout_issuers(list(market.bonds["issuer_id"]), config)
    held = rows["issuer_id"].isin(holdout).to_numpy()
    as_of_ord = np.array([d.toordinal() for d in rows["as_of"]], dtype=np.int64)
    is_train = as_of_ord < train_end.toordinal()
    is_test = as_of_ord >= cal_end.toordinal()
    is_cal = ~is_train & ~is_test

    issuer_of = dict(zip(market.bonds["bond_id"], market.bonds["issuer_id"], strict=True))
    trade_issuer = spreads["bond_id"].map(issuer_of)
    trade_ord = np.array([d.toordinal() for d in spreads["trade_date"]], dtype=np.int64)
    train_trades = spreads[(trade_ord < train_end.toordinal()) & ~trade_issuer.isin(holdout)]
    bond_static = market.bonds[["bond_id", "rating", "sector"]]
    train_trades = train_trades.merge(bond_static, on="bond_id", how="left")

    def take(mask: np.ndarray) -> pd.DataFrame:
        return rows[mask].reset_index(drop=True)

    return DatasetSplits(
        train=take(is_train & ~held),
        calibration=take(is_cal & ~held),
        test=take(is_test & ~held),
        issuer_holdout=take(is_test & held),
        train_trades=train_trades.reset_index(drop=True),
        trade_spreads=spreads,
        holdout_issuers=holdout,
        train_end=train_end,
        cal_end=cal_end,
        shock_date=shock_date,
    )
