"""Fit the matrix baseline and report its out-of-sample error and coverage.

Run with ``python -m yubival.models.run_baseline``. Reads the parquet sample
if it exists, otherwise generates it. Writes ``reports/phase2_baseline.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from yubival.config import Config
from yubival.data.generator import MarketData, generate, read_market, write_market
from yubival.features.dataset import DatasetSplits, build_dataset
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.matrix_baseline import MatrixBaseline

REPORT_PATH = Path("reports/phase2_baseline.json")


def load_or_generate(config: Config) -> MarketData:
    """Read the parquet sample written by the generator, or create it."""
    if (config.output_dir / "trades.parquet").exists():
        return read_market(config.output_dir)
    market = generate(config)
    write_market(market, config.output_dir)
    return market


def interval_metrics(
    rows: pd.DataFrame, predictions: pd.DataFrame, config: Config
) -> dict[str, float]:
    """MAE, RMSE, and coverage / mean width per nominal level, in bps."""
    truth = rows[LABEL_COLUMN].to_numpy(dtype=np.float64)
    point = predictions["spread_bps"].to_numpy(dtype=np.float64)
    error = truth - point
    out: dict[str, float] = {
        "n_rows": float(len(rows)),
        "mae_bps": float(np.mean(np.abs(error))),
        "rmse_bps": float(np.sqrt(np.mean(error**2))),
    }
    for level in config.coverage_levels():
        lower = predictions[f"lower_{level}"].to_numpy(dtype=np.float64)
        upper = predictions[f"upper_{level}"].to_numpy(dtype=np.float64)
        out[f"coverage_{level}"] = float(np.mean((truth >= lower) & (truth <= upper)))
        out[f"mean_width_{level}_bps"] = float(np.mean(upper - lower))
    return out


def evaluate(splits: DatasetSplits, config: Config) -> dict[str, dict[str, float]]:
    """Fit on training trades, calibrate, and score each held-out slice."""
    model = MatrixBaseline(config).fit(splits.train_trades).calibrate(splits.calibration)
    slices = {
        "test": splits.test,
        "test_pre_shock": splits.test[splits.test["regime"] == "pre"],
        "test_post_shock": splits.test[splits.test["regime"] == "post"],
        "issuer_holdout": splits.issuer_holdout,
    }
    return {
        name: interval_metrics(rows, model.predict(rows), config)
        for name, rows in slices.items()
        if len(rows) > 0
    }


def main() -> None:
    started = time.perf_counter()
    config = Config()
    splits = build_dataset(load_or_generate(config), config)
    built = time.perf_counter()
    results = evaluate(splits, config)
    finished = time.perf_counter()
    summary = {
        "rows": {
            "train": len(splits.train),
            "calibration": len(splits.calibration),
            "test": len(splits.test),
            "issuer_holdout": len(splits.issuer_holdout),
            "train_trades": len(splits.train_trades),
            "observed_trade_spreads": len(splits.trade_spreads),
        },
        "boundaries": {
            "train_end": splits.train_end.isoformat(),
            "cal_end": splits.cal_end.isoformat(),
            "shock_date": splits.shock_date.isoformat(),
        },
        "holdout_issuers": len(splits.holdout_issuers),
        "metrics": results,
        "seconds": {
            "dataset": round(built - started, 2),
            "baseline": round(finished - built, 2),
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["rows"]))
    for name, metrics in results.items():
        print(
            f"{name:16s} n={int(metrics['n_rows']):6d} "
            f"MAE={metrics['mae_bps']:8.2f}bps RMSE={metrics['rmse_bps']:8.2f}bps "
            f"cov80={metrics['coverage_80']:.3f} cov90={metrics['coverage_90']:.3f} "
            f"cov95={metrics['coverage_95']:.3f} width90={metrics['mean_width_90_bps']:.1f}bps"
        )
    print(f"wrote {REPORT_PATH} in {finished - started:.2f}s")


if __name__ == "__main__":
    main()
