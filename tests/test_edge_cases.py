"""Edge and adversarial valuations: every output finite, lower <= point <= upper."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from yubival.api.app import create_app
from yubival.api.service import Valuer, regular_accrual_start
from yubival.bench.benchmark import sample_requests
from yubival.features.point_in_time import FEATURE_COLUMNS
from yubival.features.trade_spreads import risk_free_yields
from yubival.pricing.schedule import coupon_schedule

from market_cache import medium_artifact, medium_config, medium_valuer

LEVELS = medium_config().coverage_levels()


def request(**overrides: Any) -> pd.DataFrame:
    as_of = medium_artifact().labels_through
    row: dict[str, Any] = {
        "rating": "BBB",
        "sector": "Industrials",
        "seniority": "Senior Unsecured",
        "coupon": 0.05,
        "maturity_date": as_of + timedelta(days=5 * 365),
        "frequency": 2,
        "day_count": "30/360",
        "callable": False,
        "issuer_id": "NEW-ISSUER",
        "as_of": as_of,
        "bond_id": None,
    }
    row.update(overrides)
    return pd.DataFrame({k: [v] for k, v in row.items()})


def assert_finite_ordered(out: pd.DataFrame) -> None:
    numeric = out.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy(dtype=np.float64)).all(), numeric.iloc[0].to_dict()
    s = out["point_spread_bps"].to_numpy()
    p = out["point_price"].to_numpy()
    for level in LEVELS:
        assert (out[f"spread_lower_{level}"].to_numpy() <= s).all()
        assert (s <= out[f"spread_upper_{level}"].to_numpy()).all()
        assert (out[f"price_lower_{level}"].to_numpy() <= p).all()
        assert (p <= out[f"price_upper_{level}"].to_numpy()).all()
    assert (p > 0.0).all()


@pytest.mark.parametrize("method", ["rolling-CQR", "ACI"])
def test_bond_with_zero_trade_history(method: str) -> None:
    out = medium_valuer().value(request(), method)  # type: ignore[arg-type]
    assert_finite_ordered(out)
    assert out["n_trades_90d"].iloc[0] == 0
    assert out["liquidity_bucket"].iloc[0] == "illiquid"


def test_tape_bond_that_never_traded() -> None:
    artifact = medium_artifact()
    as_of = artifact.labels_through
    bonds = artifact.bonds
    alive = bonds[(bonds["issue_date"] <= as_of) & (bonds["maturity_date"] > as_of)]
    never = alive[~alive["bond_id"].isin(set(artifact.trade_spreads["bond_id"]))]
    assert len(never) > 0
    row = never.iloc[0]
    out = medium_valuer().value(
        request(
            bond_id=row["bond_id"],
            issuer_id=row["issuer_id"],
            rating=row["rating"],
            sector=row["sector"],
            coupon=float(row["coupon"]),
            maturity_date=row["maturity_date"],
        )
    )
    assert_finite_ordered(out)
    assert out["n_trades_90d"].iloc[0] == 0


def test_brand_new_issuer() -> None:
    features = medium_valuer().engine.query(request(issuer_id="NEVER-SEEN-ISSUER"))
    assert features["has_issuer_comp"].iloc[0] == 0.0
    assert features["issuer_comp_n"].iloc[0] == 0.0
    assert_finite_ordered(medium_valuer().value(request(issuer_id="NEVER-SEEN-ISSUER")))


def test_maturity_shorter_than_one_coupon_period() -> None:
    as_of = medium_artifact().labels_through
    for frequency, days in ((1, 200), (2, 45), (4, 10)):
        out = medium_valuer().value(
            request(frequency=frequency, maturity_date=as_of + timedelta(days=days))
        )
        assert_finite_ordered(out)


def test_maturity_one_day_after_as_of() -> None:
    as_of = medium_artifact().labels_through
    assert_finite_ordered(medium_valuer().value(request(maturity_date=as_of + timedelta(days=1))))


@pytest.mark.parametrize("frequency", [1, 2, 4])
def test_zero_coupon_bond(frequency: int) -> None:
    out = medium_valuer().value(request(coupon=0.0, frequency=frequency))
    assert_finite_ordered(out)
    assert (out["point_price"] < 100.0).all()


def test_ccc_distressed_bond() -> None:
    as_of = medium_artifact().labels_through
    out = medium_valuer().value(
        request(
            rating="CCC",
            sector="Telecom",
            seniority="Subordinated",
            coupon=0.15,
            maturity_date=as_of + timedelta(days=int(25 * 365.25)),
            callable=True,
        )
    )
    assert_finite_ordered(out)
    bbb = medium_valuer().value(request())
    assert out["point_spread_bps"].iloc[0] > bbb["point_spread_bps"].iloc[0]


def test_negative_risk_free_rates() -> None:
    artifact = medium_artifact()
    curves = artifact.curves.copy()
    curves["beta0"] = -0.02
    curves["beta1"] = -0.005
    curves["beta2"] = 0.0
    valuer = Valuer(replace(artifact, curves=curves))
    as_of = artifact.labels_through
    rf = risk_free_yields(curves, [as_of, as_of], np.array([0.5, 10.0]))
    assert (rf < 0.0).all()
    for coupon in (0.0, 0.01, 0.05):
        out = valuer.value(request(coupon=coupon))
        assert_finite_ordered(out)
    # Negative yields can push prices above par even for a zero-coupon bond.
    assert valuer.value(request(coupon=0.0, rating="AAA"))["point_price"].iloc[0] > 100.0


def test_fat_finger_prints_in_history() -> None:
    artifact = medium_artifact()
    traded = artifact.trade_spreads["bond_id"].value_counts().index[0]
    row = artifact.bonds[artifact.bonds["bond_id"] == traded].iloc[0]
    as_of = artifact.labels_through
    junk = pd.DataFrame(
        {
            "trade_id": [10_000_001, 10_000_002, 10_000_003],
            "bond_id": [traded] * 3,
            "trade_date": [as_of - timedelta(days=d) for d in (3, 2, 1)],
            "size": [5e7, 1e4, 5e7],
            "clean_price": [1.0, 400.0, 2.0],
            "tenor_years": [5.0] * 3,
            "rf_yield": [0.03] * 3,
            "ytm": [2.0, -0.3, 1.5],
            "spread_bps": [25_000.0, -5_000.0, 40_000.0],
        }
    )
    spreads = pd.concat([artifact.trade_spreads, junk], ignore_index=True)
    valuer = Valuer(replace(artifact, trade_spreads=spreads))
    query = request(
        bond_id=traded,
        issuer_id=row["issuer_id"],
        rating=row["rating"],
        sector=row["sector"],
        seniority=row["seniority"],
        coupon=float(row["coupon"]),
        frequency=int(row["frequency"]),
        day_count=row["day_count"],
        maturity_date=row["maturity_date"],
    )
    features = valuer.engine.query(query)
    assert features["last_spread_bps"].iloc[0] == 40_000.0
    assert_finite_ordered(valuer.value(query))
    # A new bond from the same issuer sees the junk only through the median comparables.
    assert_finite_ordered(valuer.value(request(issuer_id=row["issuer_id"])))


def test_stress_10k_batch_through_api() -> None:
    valuer = medium_valuer()
    as_of = valuer.artifact.labels_through
    batch = sample_requests(valuer, 10_000, as_of, seed=99)
    bonds = []
    for rec in batch.to_dict("records"):
        bonds.append(
            {
                **{k: v for k, v in rec.items() if k not in ("maturity_date", "as_of")},
                "coupon": float(rec["coupon"]),
                "frequency": int(rec["frequency"]),
                "callable": bool(rec["callable"]),
                "maturity_date": rec["maturity_date"].isoformat(),
                "as_of": rec["as_of"].isoformat(),
            }
        )
    with TestClient(create_app(valuer=valuer)) as client:
        started = time.perf_counter()
        response = client.post("/value/batch", json={"bonds": bonds})
        seconds = time.perf_counter() - started
    assert response.status_code == 200, response.text[:500]
    results = response.json()["results"]
    assert len(results) == 10_000
    for r in results:
        assert r["point_spread_bps"] is not None and r["point_price"] is not None
        for level in ("80", "90", "95"):
            s = r["spread_intervals_bps"][level]
            assert s["lower"] is not None and s["upper"] is not None
            assert s["lower"] <= r["point_spread_bps"] <= s["upper"]
    assert seconds < 60.0, seconds


def test_query_of_tape_bond_matches_market_features() -> None:
    """A query naming a tape bond with its own terms reproduces build_features exactly."""
    valuer = medium_valuer()
    artifact = medium_artifact()
    day = artifact.labels_through
    market = valuer.engine.market_frame(day)
    sample = market.iloc[:: max(1, len(market) // 50)]
    bonds = artifact.bonds.set_index("bond_id")
    query = pd.DataFrame(
        {
            "bond_id": sample["bond_id"].to_numpy(),
            "issuer_id": sample["issuer_id"].to_numpy(),
            "rating": sample["rating"].to_numpy(),
            "sector": sample["sector"].to_numpy(),
            "seniority": sample["seniority"].to_numpy(),
            "coupon": sample["coupon"].to_numpy(),
            "frequency": sample["frequency"].to_numpy(dtype=np.int64),
            "callable": sample["callable"].to_numpy(dtype=bool),
            "maturity_date": [bonds.loc[b, "maturity_date"] for b in sample["bond_id"]],
            "as_of": [day] * len(sample),
        }
    )
    got = valuer.engine.query(query)
    np.testing.assert_array_equal(
        got[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64),
        sample[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64),
    )


@pytest.mark.parametrize(
    ("maturity", "frequency", "as_of"),
    [
        (date(2030, 8, 31), 2, date(2022, 11, 30)),
        (date(2031, 2, 28), 4, date(2022, 5, 31)),
        (date(2025, 1, 15), 1, date(2022, 6, 1)),
        (date(2023, 3, 15), 2, date(2022, 12, 1)),
    ],
)
def test_regular_accrual_start_lies_on_the_coupon_cycle(
    maturity: date, frequency: int, as_of: date
) -> None:
    start = regular_accrual_start(maturity, frequency, as_of)
    assert start <= as_of
    schedule = coupon_schedule(maturity, frequency, start)
    assert schedule[0] == start
    assert schedule[1] > as_of


def test_aci_alpha_uses_only_earlier_outcomes() -> None:
    artifact = medium_artifact()
    alpha = 0.10
    path = artifact.aci_alpha_paths[alpha]
    dates = [date.fromordinal(int(d)) for d in artifact.aci_dates]
    assert len(path) == len(dates) + 1
    assert artifact.aci_alpha(alpha, dates[0] - timedelta(days=1)) == alpha
    for k, day in enumerate(dates):
        assert artifact.aci_alpha(alpha, day) == path[k]
        assert artifact.aci_alpha(alpha, day + timedelta(days=1)) == path[k + 1]
