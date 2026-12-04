"""HTTP API: happy paths, batch, validation errors, health."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

from yubival.api.app import create_app
from yubival.api.schemas import MAX_BATCH

from market_cache import medium_artifact, medium_valuer


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(create_app(valuer=medium_valuer())) as c:
        yield c


def bond(**overrides: Any) -> dict[str, Any]:
    as_of = medium_artifact().labels_through
    body: dict[str, Any] = {
        "rating": "BBB",
        "sector": "Industrials",
        "seniority": "Senior Unsecured",
        "coupon": 0.05,
        "maturity_date": (as_of + timedelta(days=5 * 365)).isoformat(),
        "frequency": 2,
        "day_count": "30/360",
        "callable": False,
        "issuer_id": "NEW-ISSUER",
        "as_of": as_of.isoformat(),
    }
    body.update(overrides)
    return body


def assert_valid_result(result: dict[str, Any]) -> None:
    point_s = result["point_spread_bps"]
    point_p = result["point_price"]
    assert point_s is not None and math.isfinite(point_s)
    assert point_p is not None and math.isfinite(point_p)
    previous: dict[str, float] | None = None
    for level in ("80", "90", "95"):
        s = result["spread_intervals_bps"][level]
        p = result["price_intervals"][level]
        assert None not in (s["lower"], s["upper"], p["lower"], p["upper"]), (level, s, p)
        assert s["lower"] <= point_s <= s["upper"]
        assert p["lower"] <= point_p <= p["upper"]
        if previous is not None:
            assert s["lower"] <= previous["lower"] and previous["upper"] <= s["upper"]
        previous = s


def test_demo_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "<html" in response.text.lower()
    assert "yubival" in response.text.lower()


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"] == medium_artifact().model_version
    assert body["labels_through"] == medium_artifact().labels_through.isoformat()
    assert body["n_bonds_in_tape"] == len(medium_artifact().bonds)
    assert body["default_calibration_method"] == "ACI"


def test_value_happy_path(client: TestClient) -> None:
    response = client.post("/value", json=bond())
    assert response.status_code == 200, response.text
    body = response.json()
    assert_valid_result(body)
    assert body["calibration_method"] == medium_artifact().config.default_calibration_method
    assert body["calibration_method"] == "ACI"
    assert body["model_version"] == medium_artifact().model_version
    assert body["liquidity_bucket"] == "illiquid"
    assert body["n_trades_90d"] == 0
    assert body["n_comparables"] >= 0


def test_value_with_aci(client: TestClient) -> None:
    response = client.post("/value", json=bond(calibration_method="ACI"))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["calibration_method"] == "ACI"
    assert math.isfinite(body["point_spread_bps"])


def test_value_with_explicit_rolling_cqr(client: TestClient) -> None:
    response = client.post("/value", json=bond(calibration_method="rolling-CQR"))
    assert response.status_code == 200, response.text
    assert response.json()["calibration_method"] == "rolling-CQR"


def test_default_method_equals_explicit_aci(client: TestClient) -> None:
    default = client.post("/value", json=bond()).json()
    explicit = client.post("/value", json=bond(calibration_method="ACI")).json()
    assert default == explicit


def test_value_known_bond_uses_its_trades(client: TestClient) -> None:
    artifact = medium_artifact()
    traded = artifact.trade_spreads["bond_id"].value_counts().index[0]
    row = artifact.bonds[artifact.bonds["bond_id"] == traded].iloc[0]
    body = bond(
        bond_id=str(traded),
        issuer_id=str(row["issuer_id"]),
        rating=str(row["rating"]),
        sector=str(row["sector"]),
        seniority=str(row["seniority"]),
        coupon=float(row["coupon"]),
        frequency=int(row["frequency"]),
        day_count=str(row["day_count"]),
        maturity_date=row["maturity_date"].isoformat(),
    )
    response = client.post("/value", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["n_trades_90d"] > 0


def test_batch_path(client: TestClient) -> None:
    bonds = [bond(), bond(rating="AA", coupon=0.03), bond(rating="CCC", coupon=0.12)]
    response = client.post("/value/batch", json={"bonds": bonds})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n"] == 3
    for result in body["results"]:
        assert_valid_result(result)
    # Riskier rating, wider spread.
    spreads = [r["point_spread_bps"] for r in body["results"]]
    assert spreads[1] < spreads[0] < spreads[2]


def _detail(response: Any) -> str:
    return json.dumps(response.json()["detail"])


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"rating": "ZZZ"}, "unknown rating"),
        ({"sector": "Crypto"}, "unknown sector"),
        ({"seniority": "Junior"}, "unknown seniority"),
        ({"coupon": -0.01}, "coupon"),
        ({"frequency": 3}, "frequency"),
        ({"day_count": "ACT/365"}, "day_count"),
        ({"maturity_date": "2020-01-01"}, "must be after as_of"),
        ({"issuer_id": ""}, "issuer_id"),
        ({"unexpected": 1}, "unexpected"),
        ({"calibration_method": "magic"}, "calibration_method"),
    ],
)
def test_invalid_input_returns_422(
    client: TestClient, overrides: dict[str, Any], needle: str
) -> None:
    response = client.post("/value", json=bond(**overrides))
    assert response.status_code == 422, response.text
    assert needle in _detail(response)


def test_maturity_equal_to_as_of_is_rejected(client: TestClient) -> None:
    as_of = medium_artifact().labels_through.isoformat()
    response = client.post("/value", json=bond(maturity_date=as_of))
    assert response.status_code == 422
    assert "must be after as_of" in _detail(response)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_and_inf_coupon_return_422(client: TestClient, bad: float) -> None:
    content = json.dumps(bond(coupon=bad), allow_nan=True)
    assert "NaN" in content or "Infinity" in content
    response = client.post("/value", content=content, headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    assert "coupon" in _detail(response)


def test_missing_field_returns_422(client: TestClient) -> None:
    body = bond()
    del body["maturity_date"]
    response = client.post("/value", json=body)
    assert response.status_code == 422
    assert "maturity_date" in _detail(response)


def test_as_of_before_first_curve_returns_422(client: TestClient) -> None:
    response = client.post("/value", json=bond(as_of="2000-01-03", maturity_date="2005-01-03"))
    assert response.status_code == 422
    assert "before the first published risk-free curve" in _detail(response)


def test_batch_limits(client: TestClient) -> None:
    empty = client.post("/value/batch", json={"bonds": []})
    assert empty.status_code == 422
    too_many = client.post("/value/batch", json={"bonds": [bond()] * (MAX_BATCH + 1)})
    assert too_many.status_code == 422
    bad_row = client.post("/value/batch", json={"bonds": [bond(), bond(rating="ZZZ")]})
    assert bad_row.status_code == 422
    assert "unknown rating" in _detail(bad_row)


def test_artifact_loaded_once_not_per_request() -> None:
    """The app never trains or reloads: two requests share one Valuer object."""
    valuer = medium_valuer()
    app = create_app(valuer=valuer)
    with TestClient(app) as c:
        c.post("/value", json=bond())
        first = app.state.valuer
        c.post("/value", json=bond(rating="A"))
        assert app.state.valuer is first is valuer
