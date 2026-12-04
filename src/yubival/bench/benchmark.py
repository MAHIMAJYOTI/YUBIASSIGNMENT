"""Latency and throughput benchmarks for the trained valuation service.

Every timed call runs after untimed warm-up calls. Repeat counts are stored
next to each result. Two modes (:data:`BENCH_MODES`): ``quick`` is used by
``yubival run-all`` (``make run``, Docker) to keep the run short; ``full``
(``make bench``) uses 200 single-bond repeats. A 10,000-bond batch takes
seconds, so it uses ``batch_repeats``. Full-dataset feature building, model
training and the end-to-end pipeline are timed once, in the pipeline run that
produced the artifact, and are reported as such.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import date
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from yubival.api.app import create_app
from yubival.api.service import Valuer

PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "lightgbm",
    "pyarrow",
    "fastapi",
    "pydantic",
    "uvicorn",
    "joblib",
)

BENCH_MODES: dict[str, dict[str, int]] = {
    "quick": {"single_repeats": 50, "batch_repeats": 2, "warmup": 5},
    "full": {"single_repeats": 200, "batch_repeats": 5, "warmup": 10},
}


def environment(config_threads: int) -> dict[str, object]:
    ram = total_ram_bytes()
    return {
        "cpu_model": cpu_model(),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(ram / 1024**3, 1) if ram else None,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "lightgbm_threads": config_threads,
        "packages": {name: metadata.version(name) for name in PACKAGES},
    }


def cpu_model() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(value).strip()
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            )
            return out.stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def total_ram_bytes() -> int | None:
    try:
        if sys.platform == "win32":

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
            return None
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
            )
            return int(out.stdout.strip())
        if sys.platform == "linux":
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        return None
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return None


def sample_requests(valuer: Valuer, n: int, as_of: date, seed: int) -> pd.DataFrame:
    """``n`` seeded requests drawn from bonds alive on ``as_of`` (with replacement).

    Each request carries its ``bond_id``, so bonds with trade history use it.
    """
    bonds = valuer.artifact.bonds
    alive = bonds[(bonds["issue_date"] <= as_of) & (bonds["maturity_date"] > as_of)]
    rng = np.random.default_rng(seed)
    picked = alive.iloc[rng.integers(0, len(alive), size=n)].reset_index(drop=True)
    return pd.DataFrame(
        {
            "bond_id": picked["bond_id"].astype(str),
            "issuer_id": picked["issuer_id"].astype(str),
            "rating": picked["rating"],
            "sector": picked["sector"],
            "seniority": picked["seniority"],
            "coupon": picked["coupon"].to_numpy(dtype=np.float64),
            "frequency": picked["frequency"].to_numpy(dtype=np.int64),
            "day_count": picked["day_count"],
            "callable": picked["callable"].to_numpy(dtype=bool),
            "maturity_date": list(picked["maturity_date"]),
            "as_of": [as_of] * n,
        }
    )


def _timed(fn: Callable[[], object], warmup: int, repeats: int) -> np.ndarray:
    for _ in range(warmup):
        fn()
    out = np.empty(repeats)
    for i in range(repeats):
        started = time.perf_counter()
        fn()
        out[i] = (time.perf_counter() - started) * 1e3
    return out


def _latency(ms: np.ndarray, warmup: int) -> dict[str, float | int]:
    return {
        "warmup": warmup,
        "repeats": int(ms.size),
        "p50_ms": round(float(np.percentile(ms, 50)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "p99_ms": round(float(np.percentile(ms, 99)), 3),
        "mean_ms": round(float(ms.mean()), 3),
    }


def run_benchmarks(
    valuer: Valuer,
    pipeline_seconds: dict[str, float],
    *,
    mode: str = "full",
    batch_size: int = 10_000,
) -> dict[str, object]:
    if mode not in BENCH_MODES:
        raise ValueError(f"benchmark mode must be one of {sorted(BENCH_MODES)}")
    counts = BENCH_MODES[mode]
    single_repeats = counts["single_repeats"]
    batch_repeats = counts["batch_repeats"]
    warmup = counts["warmup"]
    config = valuer.config
    as_of = valuer.artifact.labels_through
    single = sample_requests(valuer, 1, as_of, config.seed)
    batch = sample_requests(valuer, batch_size, as_of, config.seed + 1)

    single_ms = _timed(lambda: valuer.value(single), warmup, single_repeats)
    features_ms = _timed(lambda: valuer.engine.query(single), warmup, single_repeats)

    payload = {
        k: (v.isoformat() if isinstance(v, date) else v)
        for k, v in single.iloc[0].to_dict().items()
    }
    payload["coupon"] = float(payload["coupon"])
    payload["frequency"] = int(payload["frequency"])
    payload["callable"] = bool(payload["callable"])
    with TestClient(create_app(valuer=valuer)) as client:

        def post() -> None:
            response = client.post("/value", json=payload)
            response.raise_for_status()

        api_ms = _timed(post, warmup, single_repeats)

    batch_ms = _timed(lambda: valuer.value(batch), 1, batch_repeats)
    out = valuer.value(batch)
    numeric = out.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    median_batch = float(np.median(batch_ms))
    return {
        "mode": mode,
        "repeat_counts": {**counts, "batch_warmup": 1, "batch_size": batch_size},
        "environment": environment(config.lgbm_num_threads),
        "as_of": as_of.isoformat(),
        "single_bond_inference": _latency(single_ms, warmup),
        "single_bond_api_roundtrip": _latency(api_ms, warmup),
        "single_bond_feature_query": _latency(features_ms, warmup),
        "batch_inference": {
            "n_bonds": batch_size,
            "warmup": 1,
            "repeats": batch_repeats,
            "median_total_ms": round(median_batch, 1),
            "min_total_ms": round(float(batch_ms.min()), 1),
            "bonds_per_second": round(batch_size / (median_batch / 1e3), 1),
            "n_nan_outputs": int(np.isnan(numeric).sum()),
        },
        "pipeline_seconds_single_run": {k: round(v, 2) for k, v in pipeline_seconds.items()},
    }


def markdown(bench: dict[str, object]) -> str:
    """Benchmarks section for ``reports/report.md``."""
    env = bench["environment"]
    assert isinstance(env, dict)
    lines = ["## Benchmarks", ""]
    lines.append(
        f"Mode: `{bench['mode']}` (`make run` and Docker use `quick`; `make bench` uses "
        "`full`). Repeat counts are listed per row."
    )
    lines.append("")
    lines.append(
        f"Machine: {env['cpu_model']}, {env['logical_cores']} logical cores, "
        f"{env['ram_gb']} GB RAM, {env['os']}, Python {env['python']}, "
        f"LightGBM threads {env['lightgbm_threads']}."
    )
    lines += ["", "| Measurement | Warm-up | Repeats | p50 ms | p95 ms | p99 ms | Mean ms |"]
    lines.append("|---|---|---|---|---|---|---|")
    for key, label in (
        ("single_bond_inference", "Single bond, in-process (features + model + price)"),
        ("single_bond_api_roundtrip", "Single bond, POST /value via TestClient"),
        ("single_bond_feature_query", "Single bond, feature query only"),
    ):
        r = bench[key]
        assert isinstance(r, dict)
        lines.append(
            f"| {label} | {r['warmup']} | {r['repeats']} | {r['p50_ms']} | {r['p95_ms']} | "
            f"{r['p99_ms']} | {r['mean_ms']} |"
        )
    b = bench["batch_inference"]
    assert isinstance(b, dict)
    lines += [
        "",
        f"Batch of {b['n_bonds']} bonds (warm-up {b['warmup']}, {b['repeats']} repeats): "
        f"median {b['median_total_ms']} ms, min {b['min_total_ms']} ms, "
        f"{b['bonds_per_second']} bonds/s, NaN outputs: {b['n_nan_outputs']}.",
        "",
        "Pipeline stages, timed once in this run (seconds):",
        "",
        "| Stage | Seconds |",
        "|---|---|",
    ]
    stages = bench["pipeline_seconds_single_run"]
    assert isinstance(stages, dict)
    lines += [f"| {k} | {v} |" for k, v in stages.items()]
    return "\n".join(lines)
