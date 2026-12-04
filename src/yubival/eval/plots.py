"""Report figures. Uses the non-interactive Agg backend, so no display is needed."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival.config import Config
from yubival.eval.evaluate import MODEL_NAMES, Evaluation
from yubival.features.point_in_time import LABEL_COLUMN

DPI: int = 110
MODEL_LABELS: dict[str, str] = {
    "baseline": "Matrix baseline",
    "cqr": "CQR (pooled)",
    "mondrian_cqr": "Mondrian CQR",
    "rolling_cqr": "Rolling CQR",
    "rolling_cqr_aci": "Default: ACI on rolling CQR",
}


def save_all(evaluation: Evaluation, config: Config, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        calibration_curve(evaluation, config, out_dir / "calibration_curve.png"),
        coverage_by_liquidity(evaluation, config, out_dir / "coverage_by_liquidity.png"),
        width_by_liquidity(evaluation, config, out_dir / "width_by_liquidity.png"),
        rolling_coverage(evaluation, config, out_dir / "rolling_coverage.png"),
        predicted_vs_true(evaluation, config, out_dir / "predicted_vs_true.png"),
    ]


def calibration_curve(evaluation: Evaluation, config: Config, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    nominal = np.array(config.coverage_levels()) / 100.0
    for ax, slice_name in zip(axes, ("test", "issuer_holdout"), strict=True):
        ax.plot([0.7, 1.0], [0.7, 1.0], color="grey", linestyle="--", label="ideal")
        rows = evaluation.metrics[evaluation.metrics["slice"] == slice_name]
        for model in MODEL_NAMES:
            row = rows[rows["model"] == model].iloc[0]
            empirical = [row[f"coverage_{level}"] for level in config.coverage_levels()]
            ax.plot(nominal, empirical, marker="o", label=MODEL_LABELS[model])
        ax.set_title(slice_name.replace("_", " "))
        ax.set_xlabel("nominal coverage")
        ax.set_xlim(0.7, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("empirical coverage")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def coverage_by_liquidity(evaluation: Evaluation, config: Config, path: Path) -> Path:
    table = evaluation.by_liquidity[evaluation.by_liquidity["slice"] == "test"]
    buckets = list(config.liquidity_bucket_labels)
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(MODEL_NAMES)
    x = np.arange(len(buckets))
    for k, model in enumerate(MODEL_NAMES):
        sub = table[table["model"] == model].set_index("group").reindex(buckets)
        ax.bar(x + k * width, sub["coverage"].to_numpy(), width, label=MODEL_LABELS[model])
    ax.axhline(0.9, color="black", linestyle="--", linewidth=1, label="nominal 90%")
    ax.set_xticks(x + width * (len(MODEL_NAMES) - 1) / 2, buckets)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("coverage of 90% interval (test)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def width_by_liquidity(evaluation: Evaluation, config: Config, path: Path) -> Path:
    test = evaluation.splits.test
    buckets = list(range(len(config.liquidity_bucket_labels)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, model in zip(axes, ("cqr", "mondrian_cqr"), strict=True):
        pred = evaluation.predictions[model]["test"]
        width = (pred["upper_90"] - pred["lower_90"]).to_numpy()
        groups = test["liquidity_bucket"].to_numpy()
        data = [width[groups == b] for b in buckets]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(buckets) + 1), list(config.liquidity_bucket_labels))
        ax.set_title(MODEL_LABELS[model])
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("90% interval width (bps, test)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def rolling_coverage(evaluation: Evaluation, config: Config, path: Path) -> Path:
    test = evaluation.splits.test
    y = test[LABEL_COLUMN].to_numpy(dtype=np.float64)
    level = 90

    def covered(model: str) -> NDArray[np.bool_]:
        pred = evaluation.predictions[model]["test"]
        return (y >= pred[f"lower_{level}"].to_numpy()) & (y <= pred[f"upper_{level}"].to_numpy())

    frame = pd.DataFrame(
        {
            "as_of": test["as_of"].to_numpy(),
            "static": covered("cqr"),
            "rolling": covered("rolling_cqr"),
            "aci": covered("rolling_cqr_aci"),
        }
    )
    daily = frame.groupby("as_of", sort=True)[["static", "rolling", "aci"]].mean()
    rolled = daily.rolling(config.rolling_window_dates, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(rolled.index, rolled["static"], label="static CQR", marker=".")
    ax.plot(rolled.index, rolled["rolling"], label="rolling CQR", marker=".")
    ax.plot(rolled.index, rolled["aci"], label="default: ACI on rolling scores", marker=".")
    ax.axhline(0.9, color="black", linestyle="--", linewidth=1, label="target 90%")
    ax.axvline(
        float(mdates.date2num(evaluation.splits.shock_date)),  # type: ignore[no-untyped-call]
        color="red",
        linestyle=":",
        label="regime shock",
    )
    ax.set_ylabel(f"coverage, {config.rolling_window_dates}-date rolling mean")
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def predicted_vs_true(evaluation: Evaluation, config: Config, path: Path) -> Path:
    test = evaluation.splits.test
    rng = np.random.default_rng(config.seed)
    n = len(test)
    take = np.sort(rng.choice(n, size=min(n, config.scatter_max_points), replace=False))
    y = test[LABEL_COLUMN].to_numpy(dtype=np.float64)[take]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for ax, model in zip(axes, ("baseline", "mondrian_cqr"), strict=True):
        point = evaluation.predictions[model]["test"]["spread_bps"].to_numpy()[take]
        ax.scatter(y, point, s=4, alpha=0.3)
        hi = float(max(y.max(), point.max()))
        lo = float(min(y.min(), point.min()))
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("true spread (bps)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("predicted spread (bps)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
