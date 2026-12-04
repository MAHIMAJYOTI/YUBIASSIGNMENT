"""``yubival`` command line: ``run-all``, ``tune``, ``value``, ``serve``."""

from __future__ import annotations

import time
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from pydantic import ValidationError

from yubival.api.schemas import BondRequest, CalibrationMethod
from yubival.api.service import Valuer
from yubival.config import Config
from yubival.models.train import DEFAULT_ARTIFACT_PATH, load_artifact

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

ArtifactOption = Annotated[
    Path, typer.Option("--artifact", help="Trained model written by run-all.")
]


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a YYYY-MM-DD date") from exc


@app.command("run-all")
def run_all(
    artifact: ArtifactOption = DEFAULT_ARTIFACT_PATH,
    bench: Annotated[
        str, typer.Option(help="Benchmark repeats: quick (make run, Docker) or full (make bench)")
    ] = "quick",
) -> None:
    """Generate data, build features, train, evaluate, benchmark, write reports."""
    from yubival.bench.benchmark import BENCH_MODES
    from yubival.pipeline import run_all as pipeline_run_all

    if bench not in BENCH_MODES:
        raise typer.BadParameter(f"--bench must be one of {sorted(BENCH_MODES)}")
    started = time.perf_counter()
    result = pipeline_run_all(Config(), artifact_path=artifact, bench_mode=bench)
    typer.echo(f"report: {result.report_path.resolve()}")
    typer.echo(f"benchmarks: {result.benchmarks_path.resolve()}")
    typer.echo(f"artifact: {result.artifact_path.resolve()}")
    typer.echo(f"wall time: {time.perf_counter() - started:.1f}s")


@app.command("tune")
def tune() -> None:
    """Choose the rolling window and ACI step on the seed-43 development market.

    Writes reports/tuning.csv. The evaluation market is never touched.
    """
    from yubival.models.tuning import tune_on_development, write_tuning

    config = Config()
    result = tune_on_development(config)
    path = write_tuning(result, config.report_dir)
    typer.echo(result.table.round(4).to_string(index=False))
    typer.echo(
        f"chosen: rolling_window_days={result.window_days}, aci_gamma={result.gamma}, "
        f"aci_alpha_slack={result.slack} "
        f"(config has {config.rolling_window_days}, {config.aci_gamma}, "
        f"{config.aci_alpha_slack})"
    )
    typer.echo(f"wrote {path.resolve()}")


@app.command("value")
def value(
    rating: Annotated[str, typer.Option(help="e.g. BBB")],
    sector: Annotated[str, typer.Option(help="e.g. Industrials")],
    maturity: Annotated[str, typer.Option(help="Maturity date, YYYY-MM-DD")],
    coupon: Annotated[float, typer.Option(help="Annual coupon as a decimal, e.g. 0.05")],
    as_of: Annotated[str, typer.Option("--as-of", help="Valuation date, YYYY-MM-DD")],
    seniority: Annotated[str, typer.Option()] = "Senior Unsecured",
    frequency: Annotated[int, typer.Option(help="Coupons per year: 1, 2 or 4")] = 2,
    day_count: Annotated[str, typer.Option(help="30/360 or ACT/ACT")] = "30/360",
    callable_: Annotated[bool, typer.Option("--callable/--not-callable")] = False,
    issuer_id: Annotated[str, typer.Option(help="Existing or new issuer id")] = "NEW-ISSUER",
    bond_id: Annotated[str | None, typer.Option(help="Use this tape bond's trades")] = None,
    method: Annotated[
        str | None, typer.Option(help="rolling-CQR or ACI (default: config, ACI)")
    ] = None,
    artifact: ArtifactOption = DEFAULT_ARTIFACT_PATH,
) -> None:
    """Value one bond and print the estimate and intervals."""
    try:
        request = BondRequest(
            rating=rating,
            sector=sector,
            seniority=seniority,
            coupon=coupon,
            maturity_date=_parse_date(maturity),
            frequency=frequency,  # type: ignore[arg-type]
            day_count=day_count,  # type: ignore[arg-type]
            callable=callable_,
            issuer_id=issuer_id,
            as_of=_parse_date(as_of),
            bond_id=bond_id,
        )
    except ValidationError as exc:
        for err in exc.errors():
            field = ".".join(str(p) for p in err["loc"]) or "request"
            typer.echo(f"invalid {field}: {err['msg']}", err=True)
        raise typer.Exit(code=2) from exc
    if method not in (None, "rolling-CQR", "ACI"):
        raise typer.BadParameter("method must be rolling-CQR or ACI")
    calibration: CalibrationMethod | None = (
        None if method is None else ("ACI" if method == "ACI" else "rolling-CQR")
    )
    valuer = Valuer(load_artifact(artifact))
    frame = pd.DataFrame({k: [v] for k, v in request.model_dump().items()})
    try:
        out = valuer.value(frame, calibration).iloc[0]
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"{rating} {sector} {coupon:.4%} maturing {maturity}, as of {as_of}")
    typer.echo(
        f"point: spread {out['point_spread_bps']:.2f} bps, clean price {out['point_price']:.4f}"
    )
    for level in valuer.config.coverage_levels():
        typer.echo(
            f"{level}%: spread [{out[f'spread_lower_{level}']:.2f}, "
            f"{out[f'spread_upper_{level}']:.2f}] bps, price "
            f"[{out[f'price_lower_{level}']:.4f}, {out[f'price_upper_{level}']:.4f}]"
        )
    typer.echo(
        f"liquidity: {out['liquidity_bucket']}, comparables: {out['n_comparables']}, "
        f"curve date: {out['curve_date']}, method: {out['calibration_method']}, "
        f"model: {out['model_version']}"
    )


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
    artifact: ArtifactOption = DEFAULT_ARTIFACT_PATH,
) -> None:
    """Start the HTTP API (loads the trained artifact once)."""
    import uvicorn

    from yubival.api.app import create_app

    uvicorn.run(create_app(artifact_path=artifact), host=host, port=port)


if __name__ == "__main__":
    app()
