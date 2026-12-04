"""Seeded synthetic credit market.

The latent spread of bond ``i`` on business day ``t`` is

    s(i, t) = NS(tenor(i, t); theta[rating(i)])
            + sector_effect(i) + seniority_effect(i)
            + issuer_effect(i) + idiosyncratic(i)
            + callable_addon(i)
            + common_factor(t)
            + widen[rating(i)] * 1{t >= t_shock}

and is then floored at ``spread_floor`` (default 0). So every latent true
credit spread is ``>= 0`` (strictly, never negative). Labels used for
training and coverage are ``true_spread * 1e4`` bps and therefore also
``>= 0``. Clipping model interval lowers at 0 bps can only remove
economically impossible values and cannot reduce coverage against these
labels. ``NS`` is the Nelson-Siegel map.
The idiosyncratic shock is Gaussian with a standard deviation that increases
as the rating gets worse, so low-rated names are genuinely harder to price.
Issuer, sector, and seniority effects are cross-sectional, not time-series.
The common factor is a small random walk shared by every bond.

The risk-free yield at the same tenor is a second Nelson-Siegel curve. Its
level, slope, and curvature follow Gaussian mean-reverting walks. On the
shock date a constant is added to the level and left there, which is a
parallel shift that does not decay through the mean reversion. The bond's
true yield is the sum of the risk-free yield and the latent spread.

A liquidity score drives a Poisson trade count. Structural zeroes never
trade. A print is the model clean price plus Gaussian noise whose variance
shrinks in proportion to ``size_ref / size``, plus, with probability
``outlier_prob``, a fat-finger jump of several price points.

``ground_truth.parquet`` and the ``is_outlier`` column are simulation labels.
Pricing models must not read them. ``is_outlier`` is stored on the tape only
so tests can find the contaminated prints without re-deriving the noise.

RNG consumption order, which is part of the reproducibility contract:

1. issuer sector labels, rating labels, issuer effects
2. bond-to-issuer assignment
3. bond categorical draws, liquidity, idiosyncratic shocks, coupon noise
4. per-bond calendar integers, in bond-id order
5. risk-free curve innovations, then the common factor
6. Poisson trade counts, then per-bond trade dates, sizes, and noise
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from yubival.config import Config, bps_to_decimal
from yubival.data.calendar import business_days, first_cycle_date
from yubival.data.curves import nelson_siegel
from yubival.pricing.daycount import parse_day_count
from yubival.pricing.pricer import BondTerms, clean_price_from_yield
from yubival.pricing.schedule import add_months

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

BOND_COLUMNS: tuple[str, ...] = (
    "bond_id",
    "issuer_id",
    "sector",
    "rating",
    "seniority",
    "coupon",
    "issue_date",
    "maturity_date",
    "frequency",
    "day_count",
    "callable",
    "face",
)
TRADE_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "bond_id",
    "trade_date",
    "size",
    "clean_price",
    "is_outlier",
)
CURVE_COLUMNS: tuple[str, ...] = ("date", "beta0", "beta1", "beta2", "tau", "regime")
GROUND_TRUTH_COLUMNS: tuple[str, ...] = (
    "date",
    "bond_id",
    "tenor_years",
    "rf_yield",
    "true_spread",
    "true_yield",
    "regime",
    "liquidity_score",
)

_BOND_SCHEMA = pa.schema(
    [
        ("bond_id", pa.string()),
        ("issuer_id", pa.string()),
        ("sector", pa.string()),
        ("rating", pa.string()),
        ("seniority", pa.string()),
        ("coupon", pa.float64()),
        ("issue_date", pa.date32()),
        ("maturity_date", pa.date32()),
        ("frequency", pa.int32()),
        ("day_count", pa.string()),
        ("callable", pa.bool_()),
        ("face", pa.float64()),
    ]
)
_TRADE_SCHEMA = pa.schema(
    [
        ("trade_id", pa.int64()),
        ("bond_id", pa.string()),
        ("trade_date", pa.date32()),
        ("size", pa.float64()),
        ("clean_price", pa.float64()),
        ("is_outlier", pa.bool_()),
    ]
)
_CURVE_SCHEMA = pa.schema(
    [
        ("date", pa.date32()),
        ("beta0", pa.float64()),
        ("beta1", pa.float64()),
        ("beta2", pa.float64()),
        ("tau", pa.float64()),
        ("regime", pa.string()),
    ]
)
_GROUND_TRUTH_SCHEMA = pa.schema(
    [
        ("date", pa.date32()),
        ("bond_id", pa.string()),
        ("tenor_years", pa.float64()),
        ("rf_yield", pa.float64()),
        ("true_spread", pa.float64()),
        ("true_yield", pa.float64()),
        ("regime", pa.string()),
        ("liquidity_score", pa.float64()),
    ]
)
_SCHEMAS = {
    "bonds.parquet": _BOND_SCHEMA,
    "trades.parquet": _TRADE_SCHEMA,
    "curves.parquet": _CURVE_SCHEMA,
    "ground_truth.parquet": _GROUND_TRUTH_SCHEMA,
}


@dataclass(frozen=True)
class MarketData:
    """One generated sample. Ground truth is evaluation-only."""

    bonds: pd.DataFrame
    trades: pd.DataFrame
    curves: pd.DataFrame
    ground_truth: pd.DataFrame


@dataclass(frozen=True)
class GenerationSummary:
    """Counts a caller can print after a run."""

    n_bonds: int
    n_issuers: int
    n_trades: int
    n_never_traded: int
    n_outlier_trades: int
    n_ground_truth_rows: int
    start_date: date
    end_date: date
    shock_date: date


@dataclass
class _BondBook:
    bond_id: list[str]
    issuer_id: list[str]
    sector: list[str]
    rating: list[str]
    seniority: list[str]
    coupon: list[float]
    issue_date: list[date]
    maturity_date: list[date]
    frequency: list[int]
    day_count: list[str]
    is_callable: list[bool]
    face: list[float]
    liquidity: FloatArray
    static_spread: FloatArray
    rating_index: IntArray
    terms: list[BondTerms]


def generate(config: Config | None = None) -> MarketData:
    """Draw a market from ``config``. The same seed produces the same frames."""
    cfg = Config() if config is None else config
    rng = np.random.default_rng(cfg.seed)
    dates = business_days(cfg.start_date, cfg.n_business_days)
    book = _draw_bonds(cfg, rng)
    beta0, beta1, beta2, shock_index = _simulate_risk_free(cfg, rng, len(dates))
    factor = _simulate_common_factor(cfg, rng, len(dates))
    tenor, rf_yield, spread, true_yield = _spread_panel(
        cfg, book, dates, beta0, beta1, beta2, factor, shock_index
    )
    trades = _simulate_trades(cfg, rng, book, dates, true_yield)
    return MarketData(
        bonds=_bond_frame(book),
        trades=trades,
        curves=_curve_frame(dates, beta0, beta1, beta2, cfg.rf_tau, shock_index),
        ground_truth=_ground_truth_frame(
            book, dates, tenor, rf_yield, spread, true_yield, shock_index
        ),
    )


def write_market(market: MarketData, output_dir: Path) -> None:
    """Write the four parquet files the rest of the pipeline reads."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "bonds.parquet": market.bonds,
        "trades.parquet": market.trades,
        "curves.parquet": market.curves,
        "ground_truth.parquet": market.ground_truth,
    }
    for name, frame in frames.items():
        _write_frame(output_dir / name, frame, _SCHEMAS[name])


def read_market(output_dir: Path) -> MarketData:
    """Load a market written by :func:`write_market`."""
    return MarketData(
        bonds=_read_frame(output_dir / "bonds.parquet"),
        trades=_read_frame(output_dir / "trades.parquet"),
        curves=_read_frame(output_dir / "curves.parquet"),
        ground_truth=_read_frame(output_dir / "ground_truth.parquet"),
    )


def summarize(market: MarketData, config: Config) -> GenerationSummary:
    """Reduce a generated market to the counts printed by the CLI."""
    traded = set(market.trades["bond_id"].tolist())
    never = sum(1 for bond_id in market.bonds["bond_id"].tolist() if bond_id not in traded)
    outliers = int(sum(1 for flag in market.trades["is_outlier"].tolist() if flag))
    shock_index = int(config.n_business_days * config.shock_fraction)
    shock_value = market.curves["date"].iloc[shock_index]
    start_value = market.curves["date"].iloc[0]
    end_value = market.curves["date"].iloc[-1]
    return GenerationSummary(
        n_bonds=len(market.bonds),
        n_issuers=config.n_issuers,
        n_trades=len(market.trades),
        n_never_traded=never,
        n_outlier_trades=outliers,
        n_ground_truth_rows=len(market.ground_truth),
        start_date=_as_date(start_value),
        end_date=_as_date(end_value),
        shock_date=_as_date(shock_value),
    )


def generate_and_write(config: Config | None = None) -> GenerationSummary:
    """Generate the sample described by ``config`` and write it to disk."""
    cfg = Config() if config is None else config
    market = generate(cfg)
    write_market(market, cfg.output_dir)
    return summarize(market, cfg)


def _draw_bonds(config: Config, rng: np.random.Generator) -> _BondBook:
    n_bonds = config.n_bonds
    n_issuers = config.n_issuers
    sector_of_issuer = _balanced_assignment(n_issuers, len(config.sectors), rng)
    rating_of_issuer = _balanced_assignment(n_issuers, len(config.ratings), rng)
    issuer_effect = rng.normal(0.0, bps_to_decimal(config.issuer_effect_std_bps), size=n_issuers)
    bond_issuer = _assign_issuers(n_bonds, n_issuers, rng)
    frequency = rng.choice(
        np.array(config.frequencies), size=n_bonds, p=np.array(config.frequency_probs)
    )
    day_count = rng.choice(
        np.array(config.day_counts), size=n_bonds, p=np.array(config.day_count_probs)
    )
    seniority = rng.choice(
        np.array(config.seniorities), size=n_bonds, p=np.array(config.seniority_probs)
    )
    is_callable = rng.random(n_bonds) < config.callable_prob
    is_zero = rng.random(n_bonds) < config.zero_coupon_prob
    is_short = rng.random(n_bonds) < config.short_bond_prob
    is_new = rng.random(n_bonds) < config.new_issue_prob
    zero_liquidity = rng.random(n_bonds) < config.zero_liquidity_fraction
    liquidity_beta = rng.beta(config.liquidity_alpha, config.liquidity_beta, size=n_bonds)
    liquidity = np.where(zero_liquidity, 0.0, liquidity_beta).astype(np.float64)
    rating_index = rating_of_issuer[bond_issuer]
    idio_std = np.array(
        [bps_to_decimal(config.idio_std_bps[int(r)]) for r in rating_index], dtype=np.float64
    )
    idiosyncratic = rng.normal(0.0, idio_std).astype(np.float64)
    coupon_noise = rng.normal(0.0, config.coupon_noise_std, size=n_bonds).astype(np.float64)

    sector_effect = np.array(
        [bps_to_decimal(v) for v in config.sector_effect_bps], dtype=np.float64
    )
    seniority_effect = {
        name: bps_to_decimal(bps)
        for name, bps in zip(config.seniorities, config.seniority_effect_bps, strict=True)
    }
    callable_addon = bps_to_decimal(config.callable_addon_bps)
    issues: list[date] = []
    maturities: list[date] = []
    for i in range(n_bonds):
        issue, maturity = _bond_dates(
            config,
            rng,
            frequency=int(frequency[i]),
            is_new=bool(is_new[i]),
            is_short=bool(is_short[i]),
        )
        issues.append(issue)
        maturities.append(maturity)

    static = np.empty(n_bonds, dtype=np.float64)
    for i in range(n_bonds):
        addon = callable_addon if bool(is_callable[i]) else 0.0
        static[i] = (
            sector_effect[int(sector_of_issuer[int(bond_issuer[i])])]
            + seniority_effect[str(seniority[i])]
            + float(issuer_effect[int(bond_issuer[i])])
            + float(idiosyncratic[i])
            + addon
        )
    coupons = _coupons(config, issues, maturities, rating_index, static, coupon_noise, is_zero)

    terms: list[BondTerms] = []
    day_counts: list[str] = []
    seniorities: list[str] = []
    frequencies: list[int] = []
    callable_flags: list[bool] = []
    for i in range(n_bonds):
        convention = parse_day_count(str(day_count[i]))
        terms.append(
            BondTerms(
                coupon=float(coupons[i]),
                maturity=maturities[i],
                frequency=int(frequency[i]),
                day_count=convention,
                dated_date=issues[i],
                face=config.face,
            )
        )
        day_counts.append(convention)
        seniorities.append(str(seniority[i]))
        frequencies.append(int(frequency[i]))
        callable_flags.append(bool(is_callable[i]))

    return _BondBook(
        bond_id=[f"B{i:05d}" for i in range(n_bonds)],
        issuer_id=[f"ISS{int(bond_issuer[i]):04d}" for i in range(n_bonds)],
        sector=[config.sectors[int(sector_of_issuer[int(bond_issuer[i])])] for i in range(n_bonds)],
        rating=[config.ratings[int(rating_index[i])] for i in range(n_bonds)],
        seniority=seniorities,
        coupon=[float(c) for c in coupons],
        issue_date=issues,
        maturity_date=maturities,
        frequency=frequencies,
        day_count=day_counts,
        is_callable=callable_flags,
        face=[config.face for _ in range(n_bonds)],
        liquidity=liquidity,
        static_spread=static,
        rating_index=np.asarray(rating_index, dtype=np.int64),
        terms=terms,
    )


def _bond_dates(
    config: Config,
    rng: np.random.Generator,
    *,
    frequency: int,
    is_new: bool,
    is_short: bool,
) -> tuple[date, date]:
    step = 12 // frequency
    offset = int(rng.integers(0, step))
    first = first_cycle_date(config.start_date, step, offset, config.coupon_day)
    max_remaining = max(config.min_seasoned_periods, round(config.max_tenor_years * frequency))
    max_past = max(1, config.max_age_years * frequency)
    if is_new:
        life = int(rng.integers(config.min_seasoned_periods, max_remaining + 1))
        return first, add_months(first, step * life)
    if is_short:
        past = int(rng.integers(1, max_past + 1))
        return add_months(first, -step * past), first
    remaining = int(rng.integers(config.min_seasoned_periods, max_remaining + 1))
    past = int(rng.integers(1, max_past + 1))
    maturity = add_months(first, step * (remaining - 1))
    issue = add_months(first, -step * past)
    return issue, maturity


def _coupons(
    config: Config,
    issues: list[date],
    maturities: list[date],
    rating_index: IntArray,
    static_spread: FloatArray,
    coupon_noise: FloatArray,
    is_zero: NDArray[np.bool_],
) -> FloatArray:
    """Set coupons so a bond is near par at the start of its observed life.

    The reference curve is the initial Nelson-Siegel curve, not the random
    path. Seasoned bonds are struck off the sample start date. Bonds issued
    during the sample are struck off their issue date, still on that initial
    curve, so a new issue is only approximately par.
    """
    n_bonds = len(issues)
    tenor = np.empty(n_bonds, dtype=np.float64)
    for i, (issue, maturity) in enumerate(zip(issues, maturities, strict=True)):
        ref = issue if issue > config.start_date else config.start_date
        tenor[i] = (maturity - ref).days / config.tenor_basis_days
    curves = config.spread_curves
    beta0 = np.array([curves[int(r)].beta0 for r in rating_index], dtype=np.float64)
    beta1 = np.array([curves[int(r)].beta1 for r in rating_index], dtype=np.float64)
    beta2 = np.array([curves[int(r)].beta2 for r in rating_index], dtype=np.float64)
    tau = np.array([curves[int(r)].tau for r in rating_index], dtype=np.float64)
    rf = nelson_siegel(tenor, config.rf_beta0, config.rf_beta1, config.rf_beta2, config.rf_tau)
    raw_spread = nelson_siegel(tenor, beta0, beta1, beta2, tau) + static_spread
    # Invariant: true credit spreads are always >= spread_floor (default 0).
    spread = np.maximum(raw_spread, config.spread_floor)
    coupon = np.clip(rf + spread + coupon_noise, config.coupon_min, config.coupon_max)
    return np.where(is_zero, 0.0, coupon).astype(np.float64)


def _simulate_risk_free(
    config: Config, rng: np.random.Generator, n_days: int
) -> tuple[FloatArray, FloatArray, FloatArray, int]:
    beta0 = np.empty(n_days, dtype=np.float64)
    beta1 = np.empty(n_days, dtype=np.float64)
    beta2 = np.empty(n_days, dtype=np.float64)
    beta0[0] = config.rf_beta0
    beta1[0] = config.rf_beta1
    beta2[0] = config.rf_beta2
    for t in range(1, n_days):
        beta0[t] = (
            beta0[t - 1]
            + config.rf_kappa * (config.rf_beta0 - beta0[t - 1])
            + float(rng.normal(0.0, config.rf_beta0_vol))
        )
        beta1[t] = (
            beta1[t - 1]
            + config.rf_kappa * (config.rf_beta1 - beta1[t - 1])
            + float(rng.normal(0.0, config.rf_beta1_vol))
        )
        beta2[t] = (
            beta2[t - 1]
            + config.rf_kappa * (config.rf_beta2 - beta2[t - 1])
            + float(rng.normal(0.0, config.rf_beta2_vol))
        )
    shock_index = int(n_days * config.shock_fraction)
    beta0[shock_index:] += config.rf_parallel_shift
    return beta0, beta1, beta2, shock_index


def _simulate_common_factor(config: Config, rng: np.random.Generator, n_days: int) -> FloatArray:
    factor = np.zeros(n_days, dtype=np.float64)
    for t in range(1, n_days):
        factor[t] = factor[t - 1] + float(rng.normal(0.0, config.common_factor_vol))
    return factor


def _spread_panel(
    config: Config,
    book: _BondBook,
    dates: list[date],
    beta0: FloatArray,
    beta1: FloatArray,
    beta2: FloatArray,
    factor: FloatArray,
    shock_index: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    n_bonds = len(book.bond_id)
    n_days = len(dates)
    tenor_panel = np.full((n_bonds, n_days), np.nan, dtype=np.float64)
    rf_panel = np.full_like(tenor_panel, np.nan)
    spread_panel = np.full_like(tenor_panel, np.nan)
    yield_panel = np.full_like(tenor_panel, np.nan)
    curves = config.spread_curves
    rating = book.rating_index
    spread_beta0 = np.array([curves[int(r)].beta0 for r in rating], dtype=np.float64)
    spread_beta1 = np.array([curves[int(r)].beta1 for r in rating], dtype=np.float64)
    spread_beta2 = np.array([curves[int(r)].beta2 for r in rating], dtype=np.float64)
    spread_tau = np.array([curves[int(r)].tau for r in rating], dtype=np.float64)
    widen = np.array(
        [bps_to_decimal(config.spread_widen_bps[int(r)]) for r in rating], dtype=np.float64
    )
    maturity_ord = np.array([day.toordinal() for day in book.maturity_date], dtype=np.int64)
    issue_ord = np.array([day.toordinal() for day in book.issue_date], dtype=np.int64)
    for t, day in enumerate(dates):
        ordinal = day.toordinal()
        tenor = (maturity_ord - ordinal) / config.tenor_basis_days
        alive = (issue_ord <= ordinal) & (maturity_ord > ordinal)
        rf = nelson_siegel(tenor, float(beta0[t]), float(beta1[t]), float(beta2[t]), config.rf_tau)
        raw = nelson_siegel(tenor, spread_beta0, spread_beta1, spread_beta2, spread_tau)
        raw = raw + book.static_spread + float(factor[t])
        if t >= shock_index:
            raw = raw + widen
        # Invariant: true credit spreads are always >= spread_floor (default 0).
        spread = np.maximum(raw, config.spread_floor)
        model_yield = rf + spread
        tenor_panel[:, t] = np.where(alive, tenor, np.nan)
        rf_panel[:, t] = np.where(alive, rf, np.nan)
        spread_panel[:, t] = np.where(alive, spread, np.nan)
        yield_panel[:, t] = np.where(alive, model_yield, np.nan)
    return tenor_panel, rf_panel, spread_panel, yield_panel


def _simulate_trades(
    config: Config,
    rng: np.random.Generator,
    book: _BondBook,
    dates: list[date],
    true_yield: FloatArray,
) -> pd.DataFrame:
    n_days = len(dates)
    intensity = (
        book.liquidity * config.max_trades_per_year * (n_days / config.business_days_per_year)
    )
    counts = rng.poisson(intensity)
    log_median = math.log(config.size_median)
    bond_ids: list[str] = []
    trade_dates: list[date] = []
    sizes: list[float] = []
    prices: list[float] = []
    outliers: list[bool] = []
    for i, bond_id in enumerate(book.bond_id):
        n_trades = int(counts[i])
        if n_trades == 0:
            continue
        valid = np.flatnonzero(np.isfinite(true_yield[i]))
        if valid.size == 0:
            continue
        chosen = np.asarray(rng.choice(valid, size=n_trades, replace=True), dtype=np.int64)
        draw_size = np.clip(
            rng.lognormal(log_median, config.size_log_sigma, size=n_trades),
            config.size_min,
            config.size_max,
        )
        sigma = config.price_noise * np.sqrt(config.size_ref / draw_size)
        noise = rng.normal(0.0, 1.0, size=n_trades) * sigma
        is_outlier = rng.random(n_trades) < config.outlier_prob
        sign = rng.choice(np.array([-1.0, 1.0]), size=n_trades)
        magnitude = rng.uniform(config.outlier_min_points, config.outlier_max_points, size=n_trades)
        noise = noise + np.where(is_outlier, sign * magnitude, 0.0)
        for j in range(n_trades):
            t_idx = int(chosen[j])
            theoretical = clean_price_from_yield(
                book.terms[i], dates[t_idx], float(true_yield[i, t_idx])
            )
            bond_ids.append(bond_id)
            trade_dates.append(dates[t_idx])
            sizes.append(float(draw_size[j]))
            prices.append(max(theoretical + float(noise[j]), config.min_print_price))
            outliers.append(bool(is_outlier[j]))
    order = sorted(
        range(len(trade_dates)),
        key=lambda k: (trade_dates[k], bond_ids[k], k),
    )
    return pd.DataFrame(
        {
            "trade_id": list(range(len(order))),
            "bond_id": [bond_ids[k] for k in order],
            "trade_date": _as_dates([trade_dates[k] for k in order]),
            "size": [sizes[k] for k in order],
            "clean_price": [prices[k] for k in order],
            "is_outlier": [outliers[k] for k in order],
        }
    )


def _bond_frame(book: _BondBook) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "bond_id": book.bond_id,
            "issuer_id": book.issuer_id,
            "sector": book.sector,
            "rating": book.rating,
            "seniority": book.seniority,
            "coupon": book.coupon,
            "issue_date": _as_dates(book.issue_date),
            "maturity_date": _as_dates(book.maturity_date),
            "frequency": book.frequency,
            "day_count": book.day_count,
            "callable": book.is_callable,
            "face": book.face,
        }
    )


def _curve_frame(
    dates: list[date],
    beta0: FloatArray,
    beta1: FloatArray,
    beta2: FloatArray,
    tau: float,
    shock_index: int,
) -> pd.DataFrame:
    regime = ["post" if t >= shock_index else "pre" for t in range(len(dates))]
    return pd.DataFrame(
        {
            "date": _as_dates(dates),
            "beta0": beta0.tolist(),
            "beta1": beta1.tolist(),
            "beta2": beta2.tolist(),
            "tau": [tau for _ in dates],
            "regime": regime,
        }
    )


def _ground_truth_frame(
    book: _BondBook,
    dates: list[date],
    tenor: FloatArray,
    rf_yield: FloatArray,
    spread: FloatArray,
    true_yield: FloatArray,
    shock_index: int,
) -> pd.DataFrame:
    bond_index, day_index = np.nonzero(np.isfinite(true_yield))
    bond_labels = np.array(book.bond_id, dtype=object)[bond_index]
    # lexsort uses the last key as the primary key: date, then bond id.
    order = np.lexsort((bond_labels, day_index))
    bond_index = bond_index[order]
    day_index = day_index[order]
    return pd.DataFrame(
        {
            "date": _as_dates([dates[int(t)] for t in day_index]),
            "bond_id": [book.bond_id[int(i)] for i in bond_index],
            "tenor_years": tenor[bond_index, day_index].tolist(),
            "rf_yield": rf_yield[bond_index, day_index].tolist(),
            "true_spread": spread[bond_index, day_index].tolist(),
            "true_yield": true_yield[bond_index, day_index].tolist(),
            "regime": ["post" if int(t) >= shock_index else "pre" for t in day_index],
            "liquidity_score": book.liquidity[bond_index].tolist(),
        }
    )


def _balanced_assignment(n: int, n_labels: int, rng: np.random.Generator) -> IntArray:
    labels = (np.arange(n, dtype=np.int64) % n_labels).copy()
    rng.shuffle(labels)
    return labels


def _assign_issuers(n_bonds: int, n_issuers: int, rng: np.random.Generator) -> IntArray:
    issuer = np.empty(n_bonds, dtype=np.int64)
    issuer[:n_issuers] = np.arange(n_issuers, dtype=np.int64)
    if n_bonds > n_issuers:
        issuer[n_issuers:] = rng.integers(0, n_issuers, size=n_bonds - n_issuers)
    rng.shuffle(issuer)
    return issuer


def _write_frame(path: Path, frame: pd.DataFrame, schema: pa.Schema) -> None:
    arrays: list[pa.Array] = []
    for field in schema:
        arrays.append(pa.array(frame[field.name].tolist(), type=field.type))
    table = pa.table(arrays, schema=schema)
    pq.write_table(table, path, compression="snappy", version="2.6")


def _read_frame(path: Path) -> pd.DataFrame:
    table = pq.read_table(path)
    raw = table.to_pandas()
    columns: dict[str, list[object]] = {}
    for field in table.schema:
        values = raw[field.name].tolist()
        if pa.types.is_date(field.type):
            columns[field.name] = [_as_date(value) for value in values]
        elif pa.types.is_boolean(field.type):
            columns[field.name] = [bool(value) for value in values]
        elif pa.types.is_integer(field.type):
            columns[field.name] = [int(value) for value in values]
        elif pa.types.is_floating(field.type):
            columns[field.name] = [float(value) for value in values]
        else:
            columns[field.name] = [None if value is None else str(value) for value in values]
    return pd.DataFrame(columns)


def _as_dates(values: list[date]) -> pd.Series:
    """Keep calendar dates as ``datetime.date`` instead of ``datetime64``."""
    return pd.Series(values, dtype=object)


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).date()
    raise TypeError(f"cannot convert {type(value).__name__} to date")


def main() -> None:
    import time

    started = time.perf_counter()
    config = Config()
    summary = generate_and_write(config)
    elapsed = time.perf_counter() - started
    print(f"output: {config.output_dir}")
    print(
        f"bonds={summary.n_bonds} issuers={summary.n_issuers} "
        f"trades={summary.n_trades} never_traded={summary.n_never_traded} "
        f"outliers={summary.n_outlier_trades} ground_truth_rows={summary.n_ground_truth_rows}"
    )
    print(
        f"window={summary.start_date.isoformat()}..{summary.end_date.isoformat()} "
        f"shock={summary.shock_date.isoformat()} elapsed_sec={elapsed:.2f}"
    )


if __name__ == "__main__":
    main()
