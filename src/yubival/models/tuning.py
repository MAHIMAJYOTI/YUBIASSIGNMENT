"""Choose the rolling window and ACI step on a separate development market.

The default method is ACI on rolling CQR scores, with two settings: the
window length ``W`` (days) and the per-date ACI step ``gamma``.

Protocol:

1. Generate a development market with ``DEV_SEED`` (43). It uses the same
   generator settings as the evaluation market, including a regime shock,
   but different random draws. The evaluation market (seed 42) and the
   out-of-sample check (seed 777) are never used here.
2. On the development market, fit the base quantile model on its train
   split, calibrate on its calibration split, then replay the method online
   over its time test split, exactly as evaluation does.
3. A candidate is *feasible* if its development-test coverage meets the
   3-sigma binomial floor at every level (shock day included). Among
   feasible candidates with worst-level margin at least
   ``ROBUST_MARGIN`` (0.01), pick the lowest interval (Winkler) score
   averaged over the levels. Ties go to the smaller slack, then the larger
   window, then the smaller step. If none clear the robust margin, pick the
   feasible candidate with the largest worst margin; if none are feasible,
   pick the largest worst margin overall.
4. Put the result in :class:`yubival.config.Config`, then evaluate it once on
   seed 42 and once on seed 777, with no re-tuning afterwards.

A calibration period cannot be used for this choice: it contains no
regime break, so it always prefers slow adaptation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from yubival.config import Config
from yubival.data.generator import generate
from yubival.eval.metrics import binomial_floor, interval_score
from yubival.features.dataset import build_dataset
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.aci import aci_predictions
from yubival.models.cqr import CQRModel, QuantileRegressors
from yubival.models.rolling import score_history

DEV_SEED = 43
WINDOW_GRID_DAYS: tuple[int, ...] = (7, 14, 30)
GAMMA_GRID: tuple[float, ...] = (0.05, 0.1, 0.2)
SLACK_GRID: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03)
ROBUST_MARGIN = 0.01


@dataclass(frozen=True)
class TuningResult:
    table: pd.DataFrame
    window_days: int
    gamma: float
    slack: float
    seed: int
    n_rows: int


def tune_on_development(config: Config, seed: int = DEV_SEED) -> TuningResult:
    if seed == config.seed:
        raise ValueError("the development seed must differ from the evaluation seed")
    dev = replace(config, seed=seed)
    splits = build_dataset(generate(dev), dev)
    regressors = QuantileRegressors(dev).fit(splits.train)
    cal_q = regressors.predict(splits.calibration)
    test_q = regressors.predict(splits.test)
    model = CQRModel(dev, regressors=regressors).calibrate(splits.calibration, cal_q)
    history = score_history(
        model,
        pd.concat([splits.calibration, splits.test], ignore_index=True),
        np.vstack([cal_q, test_q]),
    )
    rows = splits.test
    y = rows[LABEL_COLUMN].to_numpy(dtype=np.float64)

    records: list[dict[str, object]] = []
    for window in WINDOW_GRID_DAYS:
        for gamma in GAMMA_GRID:
            for slack in SLACK_GRID:
                candidate = replace(
                    dev,
                    rolling_window_days=window,
                    aci_gamma=gamma,
                    aci_alpha_slack=slack,
                )
                pred, _ = aci_predictions(model, rows, candidate, history=history, quantiles=test_q)
                record: dict[str, object] = {
                    "window_days": window,
                    "gamma": gamma,
                    "slack": slack,
                }
                margins = []
                scores = []
                for alpha, level in zip(dev.alphas, dev.coverage_levels(), strict=True):
                    lower = pred[f"lower_{level}"].to_numpy(dtype=np.float64)
                    upper = pred[f"upper_{level}"].to_numpy(dtype=np.float64)
                    coverage = float(np.mean((y >= lower) & (y <= upper)))
                    floor = binomial_floor(level / 100, len(y), dev.coverage_tolerance_sigma)
                    margins.append(coverage - floor)
                    record[f"coverage_{level}"] = coverage
                    score = interval_score(y, lower, upper, alpha)
                    record[f"interval_score_{level}"] = score
                    scores.append(score)
                record["mean_interval_score"] = float(np.mean(scores))
                record["worst_margin"] = float(min(margins))
                record["feasible"] = min(margins) >= 0.0
                records.append(record)
    table = pd.DataFrame(records)
    robust = table[table["feasible"] & (table["worst_margin"] >= ROBUST_MARGIN)]
    feasible = table[table["feasible"]]
    if not robust.empty:
        best = robust.sort_values(
            ["mean_interval_score", "slack", "window_days", "gamma"],
            ascending=[True, True, False, True],
        ).iloc[0]
    elif not feasible.empty:
        best = feasible.sort_values(
            ["worst_margin", "slack", "window_days", "gamma"],
            ascending=[False, True, False, True],
        ).iloc[0]
    else:
        best = table.sort_values(
            ["worst_margin", "slack", "window_days", "gamma"],
            ascending=[False, True, False, True],
        ).iloc[0]
    return TuningResult(
        table,
        int(best["window_days"]),
        float(best["gamma"]),
        float(best["slack"]),
        seed,
        len(rows),
    )


TUNING_FILE = "tuning.csv"


def write_tuning(result: TuningResult, out_dir: Path) -> Path:
    """Save the grid with the chosen row marked, for the report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table = result.table.copy()
    table.insert(0, "seed", result.seed)
    table["chosen"] = (
        (table["window_days"] == result.window_days)
        & (table["gamma"] == result.gamma)
        & (table["slack"] == result.slack)
    )
    path = out_dir / TUNING_FILE
    table.to_csv(path, index=False)
    return path


def read_tuning(out_dir: Path) -> pd.DataFrame | None:
    path = out_dir / TUNING_FILE
    return pd.read_csv(path) if path.exists() else None
