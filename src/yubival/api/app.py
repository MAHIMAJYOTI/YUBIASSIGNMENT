"""FastAPI app: ``GET /``, ``POST /value``, ``POST /value/batch``, ``GET /health``.

The trained artifact is loaded once at startup (``lifespan``); requests
only run inference. Start it with ``yubival serve`` or
``uvicorn yubival.api.app:app``. ``GET /`` serves the static demo page.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from yubival import __version__
from yubival.api.schemas import (
    BatchRequest,
    BatchResponse,
    BondRequest,
    Health,
    Interval,
    ValueRequest,
    ValueResponse,
    finite_or_none,
)
from yubival.api.service import CalibrationMethod, Valuer
from yubival.models.train import DEFAULT_ARTIFACT_PATH, load_artifact

_BOND_FIELDS = tuple(BondRequest.model_fields)
_DEMO_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


def create_app(valuer: Valuer | None = None, artifact_path: Path | None = None) -> FastAPI:
    """App factory. Pass ``valuer`` to skip loading from disk (tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.valuer = (
            valuer
            if valuer is not None
            else Valuer(load_artifact(artifact_path or DEFAULT_ARTIFACT_PATH))
        )
        yield

    app = FastAPI(title="yubival", version=__version__, lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the offending input, and a NaN or infinite
        # input is not valid JSON, so it would turn a 422 into a 500.
        return JSONResponse(
            status_code=422, content={"detail": jsonable_encoder(_json_safe(exc.errors()))}
        )

    @app.get("/", include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(_DEMO_PAGE, media_type="text/html; charset=utf-8")

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        v = _valuer(request)
        return Health(
            status="ok",
            model_version=v.model_version,
            labels_through=v.artifact.labels_through,
            curves_through=max(v.artifact.curves["date"]),
            n_bonds_in_tape=len(v.engine.bond_ids),
            default_calibration_method=v.default_method,
        )

    @app.post("/value", response_model=ValueResponse)
    def value(body: ValueRequest, request: Request) -> ValueResponse:
        frame = _frame([body])
        return _responses(_run(_valuer(request), frame, body.calibration_method))[0]

    @app.post("/value/batch", response_model=BatchResponse)
    def value_batch(body: BatchRequest, request: Request) -> BatchResponse:
        frame = _frame(body.bonds)
        results = _responses(_run(_valuer(request), frame, body.calibration_method))
        return BatchResponse(n=len(results), results=results)

    return app


def _json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def _valuer(request: Request) -> Valuer:
    v = request.app.state.valuer
    if not isinstance(v, Valuer):
        raise HTTPException(status_code=503, detail="model not loaded")
    return v


def _frame(bonds: list[BondRequest] | list[ValueRequest]) -> pd.DataFrame:
    return pd.DataFrame({name: [getattr(b, name) for b in bonds] for name in _BOND_FIELDS})


def _run(valuer: Valuer, frame: pd.DataFrame, method: CalibrationMethod | None) -> pd.DataFrame:
    try:
        return valuer.value(frame, method)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _responses(out: pd.DataFrame) -> list[ValueResponse]:
    levels = [c.removeprefix("spread_lower_") for c in out.columns if c.startswith("spread_lower_")]
    results: list[ValueResponse] = []
    for rec in out.to_dict("records"):
        results.append(
            ValueResponse(
                as_of=rec["as_of"],
                point_price=finite_or_none(float(rec["point_price"])),
                point_spread_bps=finite_or_none(float(rec["point_spread_bps"])),
                spread_intervals_bps={
                    lv: Interval(
                        lower=finite_or_none(float(rec[f"spread_lower_{lv}"])),
                        upper=finite_or_none(float(rec[f"spread_upper_{lv}"])),
                    )
                    for lv in levels
                },
                price_intervals={
                    lv: Interval(
                        lower=finite_or_none(float(rec[f"price_lower_{lv}"])),
                        upper=finite_or_none(float(rec[f"price_upper_{lv}"])),
                    )
                    for lv in levels
                },
                liquidity_bucket=str(rec["liquidity_bucket"]),
                n_comparables=int(rec["n_comparables"]),
                n_trades_90d=int(rec["n_trades_90d"]),
                curve_date=rec["curve_date"],
                calibration_method=rec["calibration_method"],
                model_version=str(rec["model_version"]),
            )
        )
    return results


app = create_app()
