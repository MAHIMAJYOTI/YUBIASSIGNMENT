"""Request and response models for the valuation API.

Validation happens here so bad input fails with a 422 that names the field:
unknown rating, sector or seniority; maturity on or before ``as_of``;
negative, NaN or infinite coupon; frequency outside {1, 2, 4}; unknown day
count; unknown fields.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yubival.config import Config

_VOCABULARY = Config()
MAX_BATCH = 10_000

CalibrationMethod = Literal["rolling-CQR", "ACI"]


def _one_of(value: str, allowed: tuple[str, ...], name: str) -> str:
    if value not in allowed:
        raise ValueError(f"unknown {name} {value!r}; expected one of {list(allowed)}")
    return value


class BondRequest(BaseModel):
    """Static terms of one bond plus the valuation date."""

    model_config = ConfigDict(extra="forbid")

    rating: str = Field(description="Credit rating, e.g. 'BBB'.")
    sector: str
    seniority: str = "Senior Unsecured"
    coupon: float = Field(
        ge=0.0, le=1.0, allow_inf_nan=False, description="Annual coupon as a decimal (0.05 = 5%)."
    )
    maturity_date: date
    frequency: Literal[1, 2, 4] = 2
    day_count: Literal["30/360", "ACT/ACT"] = "30/360"
    callable: bool = False
    issuer_id: str = Field(min_length=1, max_length=64)
    as_of: date
    bond_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional. If it names a bond in the trade tape, its own trades are used.",
    )

    @field_validator("rating")
    @classmethod
    def _rating(cls, value: str) -> str:
        return _one_of(value, _VOCABULARY.ratings, "rating")

    @field_validator("sector")
    @classmethod
    def _sector(cls, value: str) -> str:
        return _one_of(value, _VOCABULARY.sectors, "sector")

    @field_validator("seniority")
    @classmethod
    def _seniority(cls, value: str) -> str:
        return _one_of(value, _VOCABULARY.seniorities, "seniority")

    @model_validator(mode="after")
    def _maturity_after_as_of(self) -> BondRequest:
        if self.maturity_date <= self.as_of:
            raise ValueError(f"maturity_date {self.maturity_date} must be after as_of {self.as_of}")
        return self


_METHOD_FIELD = Field(
    default=None, description="Omit to use the server default (config.default_calibration_method)."
)


class ValueRequest(BondRequest):
    calibration_method: CalibrationMethod | None = _METHOD_FIELD


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bonds: list[BondRequest] = Field(min_length=1, max_length=MAX_BATCH)
    calibration_method: CalibrationMethod | None = _METHOD_FIELD


class Interval(BaseModel):
    """``null`` means the end is unbounded."""

    lower: float | None
    upper: float | None


class ValueResponse(BaseModel):
    as_of: date
    point_price: float | None
    point_spread_bps: float | None
    spread_intervals_bps: dict[str, Interval]
    price_intervals: dict[str, Interval]
    liquidity_bucket: str
    n_comparables: int
    n_trades_90d: int
    curve_date: date
    calibration_method: CalibrationMethod
    model_version: str


class BatchResponse(BaseModel):
    n: int
    results: list[ValueResponse]


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str
    labels_through: date
    curves_through: date
    n_bonds_in_tape: int
    default_calibration_method: CalibrationMethod


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None
