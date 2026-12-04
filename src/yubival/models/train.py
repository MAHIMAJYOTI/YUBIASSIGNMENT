"""Training step: fit the deployable model and save it with joblib.

The artifact holds everything ``POST /value`` needs, so serving never
retrains:

- the LightGBM quantile regressors and the static (pooled) CQR calibration;
- the conformity scores of every labelled row (calibration plus time-test,
  never issuer-held-out), sorted by date, for rolling CQR;
- the ACI alpha path over the labelled test dates, for ``calibration_method
  = "ACI"``;
- the public market inputs used to build features and prices: bond terms,
  observed trade spreads and published risk-free curves. Ground truth is not
  stored.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from yubival import __version__
from yubival.config import Config
from yubival.data.generator import MarketData
from yubival.eval.evaluate import label_history
from yubival.features.dataset import DatasetSplits, build_dataset
from yubival.models.aci import extended_alpha_path, run_aci
from yubival.models.cqr import CQRModel, QuantileRegressors
from yubival.models.rolling import ScoreHistory, score_history

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

DEFAULT_ARTIFACT_PATH = Path("artifacts/model.joblib")


@dataclass(frozen=True)
class ModelArtifact:
    """A trained, serialisable valuation model plus the public market inputs."""

    config: Config
    model: CQRModel
    history: ScoreHistory
    aci_dates: IntArray
    aci_alpha_paths: dict[float, FloatArray]
    labels_through: date
    bonds: pd.DataFrame
    trade_spreads: pd.DataFrame
    curves: pd.DataFrame
    model_version: str

    def aci_alpha(self, alpha: float, day: date) -> float:
        """ACI level for ``day``, using only test-date outcomes dated before ``day``.

        ``aci_alpha_paths[alpha][k]`` is the level used on ``aci_dates[k]``; the
        final entry is the level after the last labelled date.
        """
        path = self.aci_alpha_paths[alpha]
        d = day.toordinal()
        k = int(np.searchsorted(self.aci_dates, d, side="left"))
        return float(path[k])


@dataclass(frozen=True)
class TrainResult:
    artifact: ModelArtifact
    splits: DatasetSplits
    regressors: QuantileRegressors
    seconds: dict[str, float]


def train(
    market: MarketData,
    config: Config,
    splits: DatasetSplits | None = None,
    regressors: QuantileRegressors | None = None,
) -> TrainResult:
    """Build features (unless ``splits`` is given), fit, calibrate, and package.

    Pass already-fitted ``regressors`` to skip the LightGBM fit.
    """
    seconds: dict[str, float] = {}
    if splits is None:
        started = time.perf_counter()
        splits = build_dataset(market, config)
        seconds["features"] = time.perf_counter() - started
    started = time.perf_counter()
    if regressors is None:
        regressors = QuantileRegressors(config).fit(splits.train)
    seconds["fit_quantile_models"] = time.perf_counter() - started

    started = time.perf_counter()
    cal_q = regressors.predict(splits.calibration)
    test_q = regressors.predict(splits.test)
    model = CQRModel(config, regressors=regressors).calibrate(splits.calibration, cal_q)
    history = score_history(model, label_history(splits), np.vstack([cal_q, test_q]))
    aci_dates = np.array(sorted({d.toordinal() for d in splits.test["as_of"]}), dtype=np.int64)
    paths: dict[float, FloatArray] = {}
    for alpha in config.alphas:
        result = run_aci(model, splits.test, alpha, config, history=history, quantiles=test_q)
        paths[alpha] = extended_alpha_path(result, alpha, config)
    seconds["calibrate"] = time.perf_counter() - started

    artifact = ModelArtifact(
        config=config,
        model=model,
        history=history,
        aci_dates=aci_dates,
        aci_alpha_paths=paths,
        labels_through=date.fromordinal(int(history.dates[-1])),
        bonds=market.bonds,
        trade_spreads=splits.trade_spreads,
        curves=market.curves,
        model_version=model_version(regressors, config),
    )
    return TrainResult(artifact, splits, regressors, seconds)


def model_version(regressors: QuantileRegressors, config: Config) -> str:
    """Package version plus a content hash of the boosters and the config."""
    digest = hashlib.sha256(repr(config).encode())
    for text in regressors.model_strings():
        digest.update(text.encode())
    return f"{__version__}+{digest.hexdigest()[:12]}"


def save_artifact(artifact: ModelArtifact, path: Path = DEFAULT_ARTIFACT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    return path


def load_artifact(path: Path = DEFAULT_ARTIFACT_PATH) -> ModelArtifact:
    if not path.exists():
        raise FileNotFoundError(
            f"no trained model at {path}; run `yubival run-all` (or the training step) first"
        )
    artifact = joblib.load(path)
    if not isinstance(artifact, ModelArtifact):
        raise TypeError(f"{path} does not contain a ModelArtifact")
    return artifact
