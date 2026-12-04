"""Generator invariants on a reduced, still seeded, sample."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from yubival.config import Config
from yubival.data.generator import generate, read_market, write_market
from yubival.pricing import BondTerms, clean_price_from_yield
from yubival.pricing.daycount import parse_day_count
from yubival.pricing.schedule import add_months, coupon_schedule


def _small(**overrides: object) -> Config:
    base = Config()
    values: dict[str, object] = {
        "seed": 123,
        "n_bonds": 210,
        "n_issuers": 70,
        "n_business_days": 40,
    }
    values.update(overrides)
    return replace(base, **values)  # type: ignore[arg-type]


def test_default_config_constructs() -> None:
    config = Config()
    assert config.n_bonds == 2000
    assert config.n_issuers == 300
    assert config.start_date == date(2022, 1, 3)
    assert config.alphas == (0.20, 0.10, 0.05)


def test_weekend_start_is_rejected() -> None:
    with pytest.raises(ValueError, match="weekday"):
        replace(Config(), start_date=date(2022, 1, 1))


def test_same_seed_reproduces_the_market() -> None:
    config = _small()
    first = generate(config)
    second = generate(config)
    pd.testing.assert_frame_equal(first.bonds, second.bonds)
    pd.testing.assert_frame_equal(first.trades, second.trades)
    pd.testing.assert_frame_equal(first.curves, second.curves)
    pd.testing.assert_frame_equal(first.ground_truth, second.ground_truth)


def test_a_different_seed_changes_the_latent_spread() -> None:
    left = generate(_small(seed=123))
    right = generate(_small(seed=456))
    assert not np.array_equal(
        left.ground_truth["true_spread"].to_numpy(),
        right.ground_truth["true_spread"].to_numpy(),
    )


def test_market_structure_and_regime_split() -> None:
    config = _small()
    market = generate(config)
    assert list(market.bonds.columns) == [
        "bond_id",
        "issuer_id",
        "sector",
        "rating",
        "seniority",
        "coupon",
        "issue_date",
        "maturity_date",
        "frequency",
        "day_count",
        "callable",
        "face",
    ]
    assert set(market.bonds["rating"]).issubset(set(config.ratings))
    assert set(market.bonds["sector"]).issubset(set(config.sectors))
    assert set(market.bonds["frequency"]).issubset({1, 2, 4})
    assert set(market.bonds["day_count"]).issubset({"30/360", "ACT/ACT"})
    assert market.bonds["issuer_id"].nunique() == config.n_issuers
    assert market.bonds["face"].eq(config.face).all()

    shock = int(config.n_business_days * config.shock_fraction)
    regimes = market.curves["regime"].tolist()
    assert regimes == ["pre"] * shock + ["post"] * (config.n_business_days - shock)
    assert market.curves["date"].tolist()[0] == config.start_date

    # True yield is the risk-free yield plus the floored spread. Re-associating
    # the three stored float64 values leaves a few ulps, nothing like a basis point.
    gap = (
        market.ground_truth["true_yield"]
        - market.ground_truth["rf_yield"]
        - market.ground_truth["true_spread"]
    )
    assert float(gap.abs().max()) < 1e-12
    assert market.ground_truth["true_spread"].ge(config.spread_floor).all()
    assert not market.ground_truth.duplicated(["date", "bond_id"]).any()


def test_every_bond_is_on_a_regular_cycle_and_some_are_shorter_than_one_period() -> None:
    config = _small()
    bonds = generate(config).bonds
    short = 0
    for row in bonds.to_dict("records"):
        maturity: date = row["maturity_date"]
        frequency = int(row["frequency"])
        schedule = coupon_schedule(maturity, frequency, row["issue_date"])
        assert schedule[0] == row["issue_date"]
        assert schedule[-1] == maturity
        period = (maturity - add_months(maturity, -(12 // frequency))).days
        if (maturity - config.start_date).days < period:
            short += 1
    assert short >= 1


def test_zero_liquidity_bonds_never_trade() -> None:
    market = generate(_small())
    liquidity = market.ground_truth.groupby("bond_id", sort=False)["liquidity_score"].first()
    silent = set(liquidity[liquidity == 0.0].index)
    traded = set(market.trades["bond_id"].tolist())
    assert len(silent) >= 1
    assert silent.isdisjoint(traded)
    assert set(market.trades["bond_id"]).issubset(set(market.bonds["bond_id"]))


def test_low_ratings_have_wider_cross_sectional_spread() -> None:
    market = generate(_small())
    day0 = market.curves["date"].iloc[0]
    panel = market.ground_truth.merge(market.bonds[["bond_id", "rating"]], on="bond_id")
    panel = panel[panel["date"] == day0]
    aaa = panel.loc[panel["rating"] == "AAA", "true_spread"]
    ccc = panel.loc[panel["rating"] == "CCC", "true_spread"]
    assert len(aaa) >= 5
    assert len(ccc) >= 5
    assert float(ccc.std(ddof=1)) > float(aaa.std(ddof=1))


def test_shock_widens_ccc_spreads_more_than_aaa() -> None:
    market = generate(_small())
    panel = market.ground_truth.merge(market.bonds[["bond_id", "rating"]], on="bond_id")

    def shift(rating: str) -> float:
        subset = panel[panel["rating"] == rating]
        pre = float(subset.loc[subset["regime"] == "pre", "true_spread"].median())
        post = float(subset.loc[subset["regime"] == "post", "true_spread"].median())
        return post - pre

    assert shift("CCC") > shift("AAA")
    # The configured CCC widening is 320 bps. Tenor roll-down over a short
    # window cannot offset that, so the median move stays above 200 bps.
    assert shift("CCC") > 0.02


def test_outlier_prints_are_farther_from_the_model_than_ordinary_prints() -> None:
    config = _small(seed=7, n_bonds=80, n_issuers=20, outlier_prob=0.5)
    market = generate(config)
    flags = market.trades["is_outlier"].to_numpy()
    assert flags.any()
    assert (~flags).any()
    theoretical = _theoretical_prices(market)
    error = np.abs(market.trades["clean_price"].to_numpy() - theoretical)
    assert float(np.median(error[flags])) > float(np.median(error[~flags]))
    assert float(np.median(error[flags])) > 1.0
    assert float(np.median(error[~flags])) < 0.75


def test_parquet_round_trip_is_byte_identical(tmp_path: Path) -> None:
    config = _small(n_bonds=40, n_issuers=10, n_business_days=15)
    market = generate(config)
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_market(market, first)
    write_market(generate(config), second)
    for name in ("bonds.parquet", "trades.parquet", "curves.parquet", "ground_truth.parquet"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    loaded = read_market(first)
    _assert_same_values(loaded.bonds, market.bonds)
    _assert_same_values(loaded.trades, market.trades)
    _assert_same_values(loaded.curves, market.curves)
    _assert_same_values(loaded.ground_truth, market.ground_truth)


def _theoretical_prices(market: object) -> np.ndarray:
    bonds = market.bonds.set_index("bond_id")  # type: ignore[attr-defined]
    truth = market.ground_truth.set_index(["bond_id", "date"])  # type: ignore[attr-defined]
    prices: list[float] = []
    for row in market.trades.itertuples(index=False):  # type: ignore[attr-defined]
        bond = bonds.loc[row.bond_id]
        terms = BondTerms(
            coupon=float(bond.coupon),
            maturity=bond.maturity_date,
            frequency=int(bond.frequency),
            day_count=parse_day_count(str(bond.day_count)),
            dated_date=bond.issue_date,
            face=float(bond.face),
        )
        ytm = float(truth.loc[(row.bond_id, row.trade_date), "true_yield"])
        prices.append(clean_price_from_yield(terms, row.trade_date, ytm))
    return np.asarray(prices, dtype=np.float64)


def _assert_same_values(left: pd.DataFrame, right: pd.DataFrame) -> None:
    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    for column in left.columns:
        assert left[column].tolist() == right[column].tolist()
