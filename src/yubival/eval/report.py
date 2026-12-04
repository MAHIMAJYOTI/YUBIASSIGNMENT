"""Run the evaluation and write ``reports/report.md``, ``metrics.json`` and plots.

Run with ``python -m yubival.eval.report``. Every number in the report is
computed in this run; nothing is typed in by hand.
"""

from __future__ import annotations

import json
import math
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from yubival.config import Config
from yubival.eval.evaluate import (
    DEFAULT_MODEL,
    Evaluation,
    evaluate,
    period_masks,
    shock_day_mask,
)
from yubival.eval.metrics import binomial_floor
from yubival.eval.plots import save_all
from yubival.features.point_in_time import LABEL_COLUMN
from yubival.models.run_baseline import load_or_generate
from yubival.models.tuning import read_tuning


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """Render a frame as a GitHub markdown table without extra dependencies."""

    def cell(value: object) -> str:
        if isinstance(value, float):
            if math.isinf(value):
                return "inf"
            if value.is_integer() and abs(value) >= 1000:
                return f"{int(value)}"
            return f"{value:.{digits}f}"
        return str(value)

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def default_coverage(evaluation: Evaluation, config: Config) -> pd.DataFrame:
    """Default-method coverage on the time test set, with and without the shock day."""
    splits = evaluation.splits
    test = splits.test
    pred = evaluation.predictions[DEFAULT_MODEL]["test"]
    y = test[LABEL_COLUMN].to_numpy(dtype=np.float64)
    shock = shock_day_mask(test, splits.shock_date)
    masks = period_masks(test, splits.shock_date, config)
    recovered_from = splits.shock_date + timedelta(days=config.rolling_window_days)
    groups = {
        "all test dates": np.ones(len(test), dtype=bool),
        "excluding shock day": ~shock,
        "shock day only": shock,
        "pre-shock": masks["pre"],
        "post-shock, all": masks["post_all"],
        f"from {recovered_from} (shock + window)": (test["as_of"] >= recovered_from).to_numpy(),
    }
    rows: list[dict[str, object]] = []
    for name, mask in groups.items():
        n = int(mask.sum())
        row: dict[str, object] = {"rows": name, "n": n}
        meets = True
        for level in config.coverage_levels():
            lower = pred[f"lower_{level}"].to_numpy()
            upper = pred[f"upper_{level}"].to_numpy()
            coverage = float(((y >= lower) & (y <= upper))[mask].mean())
            floor = binomial_floor(level / 100, n, config.coverage_tolerance_sigma)
            row[f"cov_{level}"] = coverage
            row[f"floor_{level}"] = floor
            meets &= coverage >= floor
        row["meets_all_floors"] = "yes" if meets else "NO"
        rows.append(row)
    return pd.DataFrame(rows)


def default_by_date(evaluation: Evaluation, config: Config) -> pd.DataFrame:
    test = evaluation.splits.test
    pred = evaluation.predictions[DEFAULT_MODEL]["test"]
    y = test[LABEL_COLUMN].to_numpy(dtype=np.float64)
    frame = pd.DataFrame({"as_of": [str(d) for d in test["as_of"]]})
    for level in config.coverage_levels():
        lower = pred[f"lower_{level}"].to_numpy()
        upper = pred[f"upper_{level}"].to_numpy()
        frame[f"cov_{level}"] = (y >= lower) & (y <= upper)
    grouped = frame.groupby("as_of")
    out = grouped.mean()
    out.insert(0, "n", grouped.size())
    return out.reset_index()


def _cell(frame: pd.DataFrame, column: str, **match: object) -> float:
    rows = frame
    for key, value in match.items():
        rows = rows[rows[key] == value]
    return float(rows[column].iloc[0])


def diagnosis(evaluation: Evaluation, config: Config) -> list[str]:
    """Why rolling CQR alone missed the floors, with numbers from this run."""
    regime = evaluation.regime
    liq = evaluation.by_liquidity
    rating = evaluation.by_rating
    test_liq = liq[liq["slice"] == "test"]
    test_rating = rating[rating["slice"] == "test"]
    by_date = default_by_date(evaluation, config)
    shock_day = str(
        evaluation.splits.test["as_of"][
            shock_day_mask(evaluation.splits.test, evaluation.splits.shock_date)
        ].iloc[0]
    )
    shock_row = by_date[by_date["as_of"] == shock_day].iloc[0]

    def reg(col: str, period: str, level: int = 90) -> float:
        return _cell(regime, col, level=level, period=period)

    return [
        "## Diagnosis: where coverage is lost",
        "",
        f"1. **The shock day itself.** On {shock_day}, the first valuation date on or after "
        "the unannounced shock, every label the method may use predates the jump. Default "
        f"coverage that day is {shock_row['cov_80']:.3f} / {shock_row['cov_90']:.3f} / "
        f"{shock_row['cov_95']:.3f} (80/90/95) over {int(shock_row['n'])} rows. No conformal "
        "method can anticipate an unannounced jump; ACI restores coverage after it (see the "
        "per-date table).",
        f"2. **Window still holding pre-shock labels.** In the first "
        f"{config.regime_transition_days} days after the shock, 90% coverage is "
        f"{reg('rolling_cqr_cov', 'post_transition'):.3f} for rolling CQR and "
        f"{reg('aci_rolling_cov', 'post_transition'):.3f} for the default (ACI on rolling "
        "scores); afterwards it is "
        f"{reg('rolling_cqr_cov', 'post_adapted'):.3f} and "
        f"{reg('aci_rolling_cov', 'post_adapted'):.3f}.",
        "3. **Base-model staleness.** The LightGBM quantiles are fixed after training, so "
        "static CQR drifts even before the shock (pre-shock 90% coverage "
        f"{reg('static_cqr_cov', 'pre'):.3f}) and collapses after it "
        f"({reg('static_cqr_cov', 'post_all'):.3f}). Recalibrating on recent labels fixes the "
        f"pre-shock drift ({reg('rolling_cqr_cov', 'pre'):.3f} rolling).",
        "4. **Thin buckets.** At 90%, illiquid bonds are covered at "
        f"{_cell(test_liq, 'coverage', model='rolling_cqr', group='illiquid'):.3f} by rolling "
        f"CQR and {_cell(test_liq, 'coverage', model=DEFAULT_MODEL, group='illiquid'):.3f} by "
        "the default; CCC at "
        f"{_cell(test_rating, 'coverage', model='rolling_cqr', group='CCC'):.3f} and "
        f"{_cell(test_rating, 'coverage', model=DEFAULT_MODEL, group='CCC'):.3f}. The pooled "
        "correction is shared across buckets, so the worst buckets stay below target; "
        "Mondrian per-bucket corrections are reported above but are not time-local.",
        "",
    ]


def tuning_section(config: Config) -> list[str]:
    table = read_tuning(config.report_dir)
    lines = [
        "## Choice of window and ACI step (development market, seed 43)",
        "",
        "Tuned only on a separate development market (seed 43, same generator, its own "
        "shock). The seed-42 test set and the seed-777 check were each evaluated once with "
        "the final settings, with no re-tuning afterwards. Rule: feasible = coverage meets the "
        "3-sigma floor at 80, 90 and 95 on the development test split (shock day included); "
        "among feasible candidates with worst-level margin >= 0.01, pick the lowest mean "
        "interval score (ties: smaller slack, larger window, smaller step).",
        "",
        f"In use: `rolling_window_days = {config.rolling_window_days}`, "
        f"`aci_gamma = {config.aci_gamma}`, `aci_alpha_slack = {config.aci_alpha_slack}`.",
        "",
    ]
    if table is None:
        return [*lines, "Run `yubival tune` to regenerate `reports/tuning.csv`.", ""]
    chosen = table[table["chosen"]].iloc[0]
    matches = (
        int(chosen["window_days"]) == config.rolling_window_days
        and float(chosen["gamma"]) == config.aci_gamma
        and float(chosen["slack"]) == config.aci_alpha_slack
    )
    feasible = bool(table["feasible"].any())
    lines += [
        f"From `reports/tuning.csv` (`yubival tune`): chosen window {int(chosen['window_days'])} "
        f"days, gamma {float(chosen['gamma'])}, slack {float(chosen['slack'])}; "
        f"{'matches' if matches else 'DOES NOT MATCH'} config. "
        + (
            "At least one candidate was feasible."
            if feasible
            else "No candidate met every floor on the development market, so the "
            "largest-margin rule applied."
        ),
        "",
        markdown_table(table.drop(columns=["seed"]), digits=4),
        "",
    ]
    return lines


def build_report(
    evaluation: Evaluation,
    config: Config,
    seconds: float,
    command: str = "python -m yubival.eval.report",
    extra_sections: tuple[str, ...] = (),
) -> str:
    splits = evaluation.splits
    levels = config.coverage_levels()
    main_columns = ["slice", "model", "n", "mae_bps", "rmse_bps"]
    main_columns += [f"coverage_{lv}" for lv in levels]
    main_columns += [f"width_{lv}_bps" for lv in levels]
    score_columns = ["slice", "model", "pinball_bps"]
    score_columns += [f"interval_score_{lv}" for lv in levels]

    test_n = len(splits.test)
    pre_n = int((splits.test["regime"] == "pre").sum())
    floors = pd.DataFrame(
        {
            "nominal": [f"{lv}%" for lv in levels],
            "floor_all_test": [
                binomial_floor(lv / 100, test_n, config.coverage_tolerance_sigma) for lv in levels
            ],
            "floor_pre_shock_test": [
                binomial_floor(lv / 100, pre_n, config.coverage_tolerance_sigma) for lv in levels
            ],
        }
    )
    by_rating = evaluation.by_rating[evaluation.by_rating["slice"] == "test"].copy()
    rating_order = {r: k for k, r in enumerate(config.ratings)}
    by_rating["order"] = by_rating["group"].map(rating_order)
    by_rating = by_rating.sort_values(["model", "order"]).drop(columns=["order", "slice"])
    by_liq = evaluation.by_liquidity.copy()

    corrections = pd.DataFrame(
        [{"model": name, **values} for name, values in evaluation.corrections.items()]
    )
    price = pd.DataFrame([evaluation.price_check])
    alpha_path = pd.DataFrame(
        {
            "as_of": [str(d) for d in evaluation.aci[0.10].dates],
            "alpha_t (target 0.10)": evaluation.aci[0.10].alpha_path,
            "miscoverage": evaluation.aci[0.10].date_miscoverage,
        }
    )

    lines = [
        "# Illiquid bond valuation: evaluation report",
        "",
        f"Generated by `{command}` in {seconds:.1f} s (seed {config.seed}).",
        "",
        "## Setup",
        "",
        f"- Rows: train {len(splits.train)}, calibration {len(splits.calibration)}, "
        f"test {len(splits.test)}, issuer-held-out {len(splits.issuer_holdout)}.",
        f"- Train as-of dates before {splits.train_end}; calibration until {splits.cal_end}; "
        f"test after. Regime shock on {splits.shock_date}.",
        f"- {len(splits.holdout_issuers)} issuers are held out of train and calibration.",
        "- Target: latent true spread in bps on the as-of date. All features use trades dated "
        "strictly before the as-of date.",
        "- The time test set straddles the shock, so its rows are **not** exchangeable with the "
        "fixed calibration window. Static CQR is kept as the comparison that shows this; "
        "rolling CQR and ACI recalibrate on recent labels (dated strictly before each "
        "valuation date) to restore coverage.",
        f"- Default method (`{DEFAULT_MODEL}`, API `calibration_method = "
        f'"{config.default_calibration_method}"`): ACI on rolling CQR scores, window '
        f"{config.rolling_window_days} days, gamma {config.aci_gamma}, "
        f"alpha slack {config.aci_alpha_slack}. The ACI alpha path is "
        "learned online over the time test set (each date uses only earlier outcomes) and "
        "replayed on issuer-held-out rows of the same dates.",
        "",
        "## Default method: coverage against the 3-sigma floors (time test set)",
        "",
        "The floors are not loosened and the targets are unchanged. Coverage is shown both "
        "including and excluding the shock day.",
        "",
        markdown_table(default_coverage(evaluation, config)),
        "",
        *diagnosis(evaluation, config),
        "### Default-method coverage by as-of date",
        "",
        markdown_table(default_by_date(evaluation, config)),
        "",
        *tuning_section(config),
        "## Point and interval metrics",
        "",
        markdown_table(evaluation.metrics[main_columns]),
        "",
        "### Pinball loss and interval (Winkler) score (lower is better)",
        "",
        markdown_table(evaluation.metrics[score_columns]),
        "",
        "### 3-sigma binomial floors (assume independent rows; optimistic)",
        "",
        markdown_table(floors),
        "",
        "## Coverage before and after the regime shock (time test set)",
        "",
        f"Periods: `pre` = before {splits.shock_date}; `post_transition` = the first "
        f"{config.regime_transition_days} days after the shock (includes the shock day); "
        "`post_adapted` = after that; `post_all` = both. "
        "`static_cqr` uses the fixed calibration window. `rolling_cqr` recomputes Q per date "
        f"from labels in the previous {config.rolling_window_days} days (strictly before the "
        "date). `aci_rolling` is the default method (ACI on those rolling scores, nested "
        "intervals as served by the API). `aci_static_scores` is ACI on the fixed calibration "
        "scores. Widths in bps.",
        "",
        markdown_table(evaluation.regime),
        "",
        f"ACI updates once per as-of date with gamma = {config.aci_gamma}, "
        f"alpha clipped to [{config.aci_alpha_min}, {config.aci_alpha_max}]. "
        "Alpha path for the 90% target (rolling scores; miscoverage is of the per-level "
        "interval that drives the update):",
        "",
        markdown_table(alpha_path, digits=4),
        "",
        "## Coverage of the 90% interval by liquidity bucket",
        "",
        markdown_table(by_liq),
        "",
        "## Coverage of the 90% interval by rating (time test set)",
        "",
        markdown_table(by_rating),
        "",
        "## Conformal corrections Q (bps)",
        "",
        "Bucket 0 = illiquid, 1 = thin, 2 = liquid. Negative Q shrinks the base quantile band.",
        "",
        markdown_table(corrections),
        "",
        "## Spread to price mapping (default method, time test set)",
        "",
        "Price coverage should equal spread coverage, because the clean price is strictly "
        "decreasing in spread.",
        "",
        markdown_table(price, digits=4),
        "",
        "## Plots",
        "",
        "![Calibration curve](calibration_curve.png)",
        "",
        "![Coverage by liquidity](coverage_by_liquidity.png)",
        "",
        "![Interval width by liquidity](width_by_liquidity.png)",
        "",
        "![Rolling coverage: static CQR, rolling CQR, ACI](rolling_coverage.png)",
        "",
        "![Predicted vs true spread](predicted_vs_true.png)",
        "",
    ]
    for section in extra_sections:
        lines += [section, ""]
    return "\n".join(lines)


def to_json(evaluation: Evaluation, config: Config, seconds: float) -> dict[str, object]:
    def records(frame: pd.DataFrame) -> list[dict[str, object]]:
        return json.loads(frame.to_json(orient="records"))  # type: ignore[no-any-return]

    return {
        "seconds": round(seconds, 2),
        "metrics": records(evaluation.metrics),
        "regime": records(evaluation.regime),
        "by_liquidity": records(evaluation.by_liquidity),
        "by_rating": records(evaluation.by_rating),
        "corrections": evaluation.corrections,
        "price_check": evaluation.price_check,
        "default_method": {
            "name": DEFAULT_MODEL,
            "coverage": records(default_coverage(evaluation, config)),
        },
    }


def write_reports(
    evaluation: Evaluation,
    config: Config,
    seconds: float,
    command: str = "python -m yubival.eval.report",
    extra_sections: tuple[str, ...] = (),
) -> Path:
    """Write ``report.md`` and ``metrics.json`` (plots are written separately)."""
    out_dir: Path = config.report_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(evaluation, config, seconds, command, extra_sections)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps(to_json(evaluation, config, seconds), indent=2), encoding="utf-8"
    )
    return out_dir / "report.md"


def print_summary(evaluation: Evaluation) -> None:
    columns = [
        "slice",
        "model",
        "mae_bps",
        "coverage_80",
        "coverage_90",
        "coverage_95",
        "width_90_bps",
    ]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(evaluation.metrics[columns].round(3).to_string(index=False))
        print()
        print(evaluation.regime.round(3).to_string(index=False))


def main() -> None:
    started = time.perf_counter()
    config = Config()
    evaluation = evaluate(load_or_generate(config), config)
    save_all(evaluation, config, config.report_dir)
    seconds = time.perf_counter() - started
    path = write_reports(evaluation, config, seconds)
    print_summary(evaluation)
    print(f"wrote {path} in {seconds:.1f}s")


if __name__ == "__main__":
    main()
