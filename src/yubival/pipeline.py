"""End-to-end pipeline behind ``yubival run-all``.

generate data -> build features -> train and save the artifact -> evaluate
and plot -> benchmark the saved artifact -> write reports. Every stage's
wall time is recorded in ``reports/benchmarks.json`` and the report.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from yubival.api.service import Valuer
from yubival.bench.benchmark import markdown, run_benchmarks
from yubival.config import Config
from yubival.data.generator import generate, write_market
from yubival.eval.evaluate import evaluate
from yubival.eval.plots import save_all
from yubival.eval.report import print_summary, write_reports
from yubival.features.dataset import build_dataset
from yubival.models.train import DEFAULT_ARTIFACT_PATH, load_artifact, save_artifact, train

T = TypeVar("T")


@dataclass(frozen=True)
class RunResult:
    seconds: dict[str, float]
    report_path: Path
    benchmarks_path: Path
    artifact_path: Path


def run_all(
    config: Config,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    log: Callable[[str], None] = print,
    bench_mode: str = "quick",
) -> RunResult:
    started = time.perf_counter()
    seconds: dict[str, float] = {}

    def stage(name: str, fn: Callable[[], T]) -> T:
        t = time.perf_counter()
        value = fn()
        seconds[name] = time.perf_counter() - t
        log(f"[{time.perf_counter() - started:6.1f}s] {name}: {seconds[name]:.2f}s")
        return value

    market = stage("generate_data", lambda: generate(config))
    stage("write_data", lambda: write_market(market, config.output_dir))
    splits = stage("build_features", lambda: build_dataset(market, config))
    result = stage("train", lambda: train(market, config, splits))
    seconds["train.fit_quantile_models"] = result.seconds["fit_quantile_models"]
    seconds["train.calibrate"] = result.seconds["calibrate"]
    stage("save_artifact", lambda: save_artifact(result.artifact, artifact_path))
    evaluation = stage(
        "evaluate",
        lambda: evaluate(market, config, splits=splits, regressors=result.regressors),
    )
    stage("plots", lambda: save_all(evaluation, config, config.report_dir))
    valuer = stage("load_artifact", lambda: Valuer(load_artifact(artifact_path)))
    bench = stage("benchmarks", lambda: run_benchmarks(valuer, seconds, mode=bench_mode))

    total = time.perf_counter() - started
    seconds["end_to_end"] = total
    bench["pipeline_seconds_single_run"] = {k: round(v, 2) for k, v in seconds.items()}
    config.report_dir.mkdir(parents=True, exist_ok=True)
    bench_path = config.report_dir / "benchmarks.json"
    bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    report_path = write_reports(
        evaluation,
        config,
        total,
        command="yubival run-all",
        extra_sections=(markdown(bench),),
    )
    print_summary(evaluation)
    log(f"run-all finished in {time.perf_counter() - started:.1f}s (wall)")
    return RunResult(seconds, report_path, bench_path, artifact_path)
