"""Small seeded markets shared across test modules, built once per session."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import pandas as pd

from yubival.api.service import Valuer
from yubival.config import Config
from yubival.data.generator import MarketData, generate
from yubival.eval.evaluate import label_history
from yubival.features.dataset import DatasetSplits, build_dataset
from yubival.features.trade_spreads import observed_trade_spreads
from yubival.models.aci import aci_predictions
from yubival.models.cqr import CQRModel, QuantileRegressors
from yubival.models.matrix_baseline import MatrixBaseline
from yubival.models.rolling import RollingCQR
from yubival.models.train import ModelArtifact, train


def small_config(seed: int = 123) -> Config:
    return replace(
        Config(),
        seed=seed,
        n_bonds=210,
        n_issuers=70,
        n_business_days=60,
    )


@lru_cache(maxsize=4)
def small_market(seed: int = 123) -> MarketData:
    return generate(small_config(seed))


@lru_cache(maxsize=4)
def small_spreads(seed: int = 123) -> pd.DataFrame:
    market = small_market(seed)
    return observed_trade_spreads(market.bonds, market.trades, market.curves, small_config(seed))


@lru_cache(maxsize=4)
def small_splits(seed: int = 123) -> DatasetSplits:
    return build_dataset(small_market(seed), small_config(seed))


def medium_config() -> Config:
    """Large enough for coverage statistics, with both regimes in the test window."""
    return replace(
        Config(),
        seed=2024,
        n_bonds=800,
        n_issuers=150,
        n_business_days=250,
    )


@lru_cache(maxsize=1)
def medium_market() -> MarketData:
    return generate(medium_config())


@lru_cache(maxsize=1)
def medium_splits() -> DatasetSplits:
    return build_dataset(medium_market(), medium_config())


@lru_cache(maxsize=1)
def medium_models() -> tuple[MatrixBaseline, CQRModel, CQRModel]:
    config = medium_config()
    splits = medium_splits()
    baseline = MatrixBaseline(config).fit(splits.train_trades).calibrate(splits.calibration)
    regressors = QuantileRegressors(config).fit(splits.train)
    pooled = CQRModel(config, regressors=regressors).calibrate(splits.calibration)
    mondrian = CQRModel(config, mondrian=True, regressors=regressors).calibrate(splits.calibration)
    return baseline, pooled, mondrian


@lru_cache(maxsize=1)
def medium_rolling() -> RollingCQR:
    _, pooled, _ = medium_models()
    return RollingCQR(pooled, label_history(medium_splits()))


@lru_cache(maxsize=1)
def medium_default() -> pd.DataFrame:
    """The default method (ACI on rolling scores) on the medium time test set."""
    _, pooled, _ = medium_models()
    pred, _ = aci_predictions(
        pooled, medium_splits().test, medium_config(), history=medium_rolling().history
    )
    return pred


@lru_cache(maxsize=1)
def medium_artifact() -> ModelArtifact:
    _, pooled, _ = medium_models()
    return train(
        medium_market(), medium_config(), medium_splits(), regressors=pooled.regressors
    ).artifact


@lru_cache(maxsize=1)
def medium_valuer() -> Valuer:
    return Valuer(medium_artifact())
