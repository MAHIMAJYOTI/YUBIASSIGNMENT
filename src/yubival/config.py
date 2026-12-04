"""Single source of numeric configuration.

Market-simulation parameters, seeds, and the conformal alpha levels live here
so model and data code do not carry unlabeled literals. Rates stored on
:class:`NelsonSiegel` are decimals (``0.01`` is 100 basis points). Additive
spread shocks that are easier to read in basis points are marked ``_bps`` and
converted at the boundary with :func:`bps_to_decimal`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import date
from pathlib import Path


def bps_to_decimal(basis_points: float) -> float:
    """Convert basis points to a decimal rate. 1 bp = 0.0001."""
    return basis_points * 1e-4


@dataclass(frozen=True)
class NelsonSiegel:
    """Nelson-Siegel parameters.

    The continuously-quoted annual rate at tenor ``t`` (in years) is

        r(t) = b0 + b1 * (1 - exp(-t/tau)) / (t/tau)
             + b2 * [(1 - exp(-t/tau)) / (t/tau) - exp(-t/tau)].

    The short-rate limit is ``b0 + b1`` and the long-rate limit is ``b0``.
    A negative ``b1`` is an upward-sloping curve.
    """

    beta0: float
    beta1: float
    beta2: float
    tau: float

    def __post_init__(self) -> None:
        if self.tau <= 0.0:
            raise ValueError("Nelson-Siegel tau must be positive")


@dataclass(frozen=True)
class Config:
    """Reproducible experiment configuration.

    The time split leaves the regime shock inside the test window so a later
    comparison can measure coverage before and after the break. With
    ``shock_fraction = 0.80``, ``train_end_fraction = 0.50`` and
    ``cal_end_fraction = 0.70``:

    - train is entirely pre-shock (used to fit the quantile regressors),
    - calibration is entirely pre-shock (used for conformal scores),
    - test contains a pre-shock slice and the whole post-shock regime.

    ``alphas`` are miscoverage levels in the sense of Romano, Patterson, and
    Candes (2019): the interval for ``alpha`` targets coverage ``1 - alpha``.
    A smaller alpha is the wider interval, and those intervals are required
    to nest.
    """

    seed: int = 42
    n_bonds: int = 2000
    n_issuers: int = 300
    n_business_days: int = 500
    start_date: date = date(2022, 1, 3)
    output_dir: Path = Path("data/generated")

    # Fractions of the business-day sample. The shock starts at shock_fraction.
    shock_fraction: float = 0.80
    train_end_fraction: float = 0.50
    cal_end_fraction: float = 0.70
    # Miscoverage of the 80%, 90%, and 95% prediction intervals.
    alphas: tuple[float, ...] = (0.20, 0.10, 0.05)
    coverage_tolerance_sigma: float = 3.0

    ratings: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
    sectors: tuple[str, ...] = (
        "Financials",
        "Energy",
        "Industrials",
        "Utilities",
        "Consumer",
        "Healthcare",
        "Technology",
        "Telecom",
    )
    seniorities: tuple[str, ...] = (
        "Senior Secured",
        "Senior Unsecured",
        "Subordinated",
    )
    frequencies: tuple[int, ...] = (1, 2, 4)
    day_counts: tuple[str, ...] = ("30/360", "ACT/ACT")
    frequency_probs: tuple[float, ...] = (0.15, 0.70, 0.15)
    day_count_probs: tuple[float, ...] = (0.50, 0.50)
    seniority_probs: tuple[float, ...] = (0.25, 0.60, 0.15)

    face: float = 100.0
    coupon_day: int = 15
    coupon_min: float = 0.0
    coupon_max: float = 0.18
    coupon_noise_std: float = 0.005
    zero_coupon_prob: float = 0.04
    callable_prob: float = 0.25
    callable_addon_bps: float = 25.0
    short_bond_prob: float = 0.06
    new_issue_prob: float = 0.08
    min_seasoned_periods: int = 2
    max_tenor_years: float = 30.0
    max_age_years: int = 10
    tenor_basis_days: float = 365.25

    # Issuer effects are the only Gaussian random effect drawn per issuer.
    # Sector and seniority premia are fixed DGP parameters (not fitted).
    issuer_effect_std_bps: float = 20.0
    sector_effect_bps: tuple[float, ...] = (-12.0, -6.0, 0.0, 4.0, 9.0, 14.0, -3.0, 18.0)
    seniority_effect_bps: tuple[float, ...] = (-15.0, 0.0, 50.0)
    # Idiosyncratic bond noise, strictly increasing as credit quality falls.
    idio_std_bps: tuple[float, ...] = (4.0, 6.0, 10.0, 18.0, 35.0, 55.0, 90.0)
    # Permanent spread widening, in bps, applied on and after the shock.
    spread_widen_bps: tuple[float, ...] = (10.0, 15.0, 25.0, 50.0, 100.0, 180.0, 320.0)
    spread_floor: float = 0.0
    common_factor_vol: float = 0.00002

    # Risk-free Nelson-Siegel level. The random walk mean-reverts to these
    # values; the parallel shift is then added to beta0 for the post regime
    # so the break does not decay away.
    rf_beta0: float = 0.040
    rf_beta1: float = -0.015
    rf_beta2: float = -0.010
    rf_tau: float = 2.0
    rf_kappa: float = 0.005
    rf_beta0_vol: float = 0.00008
    rf_beta1_vol: float = 0.00005
    rf_beta2_vol: float = 0.00005
    rf_parallel_shift: float = 0.0080

    # Rating x tenor spread curves. Index-aligned with ``ratings``.
    # Long rate is beta0; short rate is beta0 + beta1.
    # AAA/AA/A/BBB slope gently upward. BB is flatter. B and CCC are inverted.
    spread_curves: tuple[NelsonSiegel, ...] = (
        NelsonSiegel(0.0040, -0.0015, 0.0005, 3.0),
        NelsonSiegel(0.0060, -0.0020, 0.0008, 3.0),
        NelsonSiegel(0.0090, -0.0025, 0.0010, 2.8),
        NelsonSiegel(0.0150, -0.0030, 0.0020, 2.5),
        NelsonSiegel(0.0280, -0.0020, 0.0040, 2.2),
        NelsonSiegel(0.0450, 0.0050, 0.0050, 2.0),
        NelsonSiegel(0.0800, 0.0250, -0.0100, 1.8),
    )

    # Liquidity and the trade tape. A structural zero-liquidity share never
    # trades. Everyone else gets a Beta score; the daily Poisson intensity is
    # ``liquidity * max_trades_per_year / business_days_per_year``.
    zero_liquidity_fraction: float = 0.20
    liquidity_alpha: float = 0.70
    liquidity_beta: float = 3.0
    max_trades_per_year: float = 36.0
    business_days_per_year: float = 252.0
    size_median: float = 1_000_000.0
    size_log_sigma: float = 0.75
    size_min: float = 50_000.0
    size_max: float = 50_000_000.0
    # Price-point noise at ``size_ref``. Variance scales as size_ref / size.
    price_noise: float = 0.10
    size_ref: float = 1_000_000.0
    outlier_prob: float = 0.015
    outlier_min_points: float = 1.5
    outlier_max_points: float = 6.0
    min_print_price: float = 1.0

    # Point-in-time features. Windows are calendar days ending strictly
    # before the as-of date. As-of dates are every ``asof_stride_days``-th
    # business day after a warm-up, so early rows already have history.
    asof_warmup_days: int = 20
    asof_stride_days: int = 5
    recent_window_days: int = 30
    activity_window_days: int = 90
    comparable_window_days: int = 90
    # Bucket thresholds on the bond's own trade count in the activity window:
    # 0 trades is "illiquid", 1-2 is "thin", 3 or more is "liquid".
    liquidity_bucket_edges: tuple[int, ...] = (1, 3)
    liquidity_bucket_labels: tuple[str, ...] = ("illiquid", "thin", "liquid")
    # Minimum past trades in a rating before its tenor slope is estimated.
    slope_min_trades: int = 30
    issuer_holdout_fraction: float = 0.15
    issuer_holdout_seed_offset: int = 1

    # Matrix baseline. The last tenor bucket is open-ended.
    tenor_bucket_edges: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0)
    min_bucket_trades: int = 5
    min_bucket_residuals: int = 30

    # LightGBM quantile regressors, one per quantile level. ``deterministic``
    # with a fixed thread count makes repeated fits bit-identical.
    lgbm_n_estimators: int = 300
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 31
    lgbm_min_child_samples: int = 50
    lgbm_subsample: float = 0.8
    lgbm_subsample_freq: int = 1
    lgbm_colsample_bytree: float = 0.8
    lgbm_reg_lambda: float = 1.0
    lgbm_num_threads: int = 4
    # Mondrian conformal: a liquidity bucket with fewer calibration rows
    # uses the pooled correction.
    mondrian_min_group: int = 30

    # Default calibration for the API, CLI and report: "ACI" is ACI stacked
    # on rolling CQR scores; "rolling-CQR" is rolling CQR at fixed alpha.
    default_calibration_method: str = "ACI"

    # Adaptive conformal inference. One step per as-of date, using that
    # date's miscoverage rate, so ``aci_gamma`` is a per-date step size.
    # ``rolling_window_days``, ``aci_gamma`` and ``aci_alpha_slack`` were
    # chosen by yubival.models.tuning on a separate development market
    # (seed 43) over windows {7,14,30} x gamma {0.05,0.1,0.2} x slack
    # {0,0.01,0.02,0.03}. The evaluation market (seed 42) is never used for
    # the choice. Among feasible candidates with worst-level margin >= 0.01,
    # (7, 0.05, 0.03) has the lowest mean Winkler score. Slack subtracts
    # from alpha_t when forming Q, so intervals are slightly wider than
    # plain ACI.
    aci_gamma: float = 0.05
    aci_alpha_min: float = 0.001
    aci_alpha_max: float = 0.5
    aci_alpha_slack: float = 0.03

    # Rolling (time-local) conformal calibration. Rows valued on ``d`` use
    # scores from labelled rows with ``d - rolling_window_days <= as_of < d``.
    # Below ``rolling_min_points`` such rows, the static pooled calibration
    # scores are used instead.
    rolling_window_days: int = 7
    rolling_min_points: int = 30
    # Reporting only: test rows within this many days after the shock form
    # the "post_transition" period.
    regime_transition_days: int = 30

    report_dir: Path = Path("reports")
    rolling_window_dates: int = 3
    scatter_max_points: int = 5000

    def __post_init__(self) -> None:
        if self.n_bonds < 1:
            raise ValueError("n_bonds must be positive")
        if not 1 <= self.n_issuers <= self.n_bonds:
            raise ValueError("n_issuers must lie between 1 and n_bonds")
        if self.n_business_days < 10:
            raise ValueError("n_business_days must be at least 10")
        if self.start_date.weekday() >= 5:
            raise ValueError("start_date must be a weekday")
        if not 0.0 < self.shock_fraction < 1.0:
            raise ValueError("shock_fraction must lie in (0, 1)")
        shock_index = int(self.n_business_days * self.shock_fraction)
        if shock_index <= 0 or shock_index >= self.n_business_days:
            raise ValueError("shock_fraction must leave both a pre and a post regime")
        if not 0.0 < self.train_end_fraction < self.cal_end_fraction < 1.0:
            raise ValueError("time split must satisfy 0 < train < cal < 1")
        if self.cal_end_fraction > self.shock_fraction:
            raise ValueError("calibration window must end at or before the shock")
        if any(not 0.0 < alpha < 1.0 for alpha in self.alphas):
            raise ValueError("alphas must lie in (0, 1)")
        if tuple(sorted(self.alphas, reverse=True)) != self.alphas:
            raise ValueError("alphas must be listed from widest miscoverage to tightest")
        self._check_alignment()
        self._check_probs("frequency_probs", self.frequency_probs, len(self.frequencies))
        self._check_probs("day_count_probs", self.day_count_probs, len(self.day_counts))
        self._check_probs("seniority_probs", self.seniority_probs, len(self.seniorities))
        if any(freq not in (1, 2, 4) for freq in self.frequencies):
            raise ValueError("frequencies must be 1, 2, or 4 so that coupons divide the year")
        if self.tenor_basis_days <= 0.0 or self.face <= 0.0:
            raise ValueError("tenor_basis_days and face must be positive")
        if not 1 <= self.coupon_day <= 28:
            raise ValueError("coupon_day must lie in 1..28 so every month is valid")
        if self.rf_tau <= 0.0 or self.rf_kappa < 0.0:
            raise ValueError("rf_tau must be positive and rf_kappa must be non-negative")
        if not 0.0 <= self.zero_liquidity_fraction < 1.0:
            raise ValueError("zero_liquidity_fraction must lie in [0, 1)")
        if self.max_trades_per_year <= 0.0 or self.business_days_per_year <= 0.0:
            raise ValueError("trade intensity parameters must be positive")
        if (
            self.size_min <= 0.0
            or self.size_min > self.size_median
            or self.size_median > self.size_max
        ):
            raise ValueError("trade sizes must satisfy 0 < min <= median <= max")
        if self.price_noise < 0.0 or self.size_ref <= 0.0:
            raise ValueError("price noise parameters are invalid")
        if not 0.0 <= self.outlier_prob <= 1.0:
            raise ValueError("outlier_prob must lie in [0, 1]")
        if self.outlier_min_points <= 0.0 or self.outlier_min_points > self.outlier_max_points:
            raise ValueError("outlier point range is invalid")
        if tuple(sorted(self.idio_std_bps)) != self.idio_std_bps:
            raise ValueError("idio_std_bps must increase as rating quality falls")
        if self.spread_floor < 0.0:
            raise ValueError("spread_floor must be non-negative")
        self._check_features()

    def _check_features(self) -> None:
        if self.asof_warmup_days < 0 or self.asof_stride_days < 1:
            raise ValueError("as-of sampling needs warmup >= 0 and stride >= 1")
        windows = (
            self.recent_window_days,
            self.activity_window_days,
            self.comparable_window_days,
        )
        if any(window < 1 for window in windows):
            raise ValueError("feature windows must be at least one day")
        edges = self.liquidity_bucket_edges
        if tuple(sorted(edges)) != edges or len(set(edges)) != len(edges) or edges[0] < 1:
            raise ValueError("liquidity_bucket_edges must be strictly increasing and >= 1")
        if len(self.liquidity_bucket_labels) != len(edges) + 1:
            raise ValueError("liquidity_bucket_labels needs one more entry than the edges")
        if self.slope_min_trades < 3:
            raise ValueError("slope_min_trades must be at least 3")
        if not 0.0 < self.issuer_holdout_fraction < 1.0:
            raise ValueError("issuer_holdout_fraction must lie in (0, 1)")
        tenor_edges = self.tenor_bucket_edges
        if tenor_edges[0] != 0.0 or any(b <= a for a, b in itertools.pairwise(tenor_edges)):
            raise ValueError("tenor_bucket_edges must start at 0 and strictly increase")
        if self.min_bucket_trades < 1 or self.min_bucket_residuals < 1:
            raise ValueError("bucket minimums must be positive")
        if self.lgbm_n_estimators < 1 or self.lgbm_num_threads < 1:
            raise ValueError("LightGBM needs at least one tree and one thread")
        if self.mondrian_min_group < 1:
            raise ValueError("mondrian_min_group must be positive")
        if not 0.0 < self.aci_alpha_min < self.aci_alpha_max < 1.0:
            raise ValueError("ACI alpha bounds must satisfy 0 < min < max < 1")
        if self.aci_gamma <= 0.0:
            raise ValueError("aci_gamma must be positive")
        if self.aci_alpha_slack < 0.0:
            raise ValueError("aci_alpha_slack must be non-negative")
        if self.rolling_window_days < 1 or self.rolling_min_points < 1:
            raise ValueError("rolling window and minimum points must be positive")
        if self.regime_transition_days < 1:
            raise ValueError("regime_transition_days must be positive")
        if self.default_calibration_method not in ("rolling-CQR", "ACI"):
            raise ValueError("default_calibration_method must be 'rolling-CQR' or 'ACI'")
        if any(not self.aci_alpha_min <= a <= self.aci_alpha_max for a in self.alphas):
            raise ValueError("every target alpha must lie inside the ACI bounds")

    def quantile_levels(self) -> tuple[float, ...]:
        """Sorted quantile levels: alpha/2 and 1 - alpha/2 for each alpha, plus 0.5."""
        levels = {0.5}
        for alpha in self.alphas:
            levels.add(alpha / 2.0)
            levels.add(1.0 - alpha / 2.0)
        return tuple(sorted(levels))

    def coverage_levels(self) -> tuple[int, ...]:
        """Nominal coverage in percent for each alpha, e.g. 0.10 -> 90."""
        return tuple(round((1.0 - alpha) * 100) for alpha in self.alphas)

    def _check_alignment(self) -> None:
        n_ratings = len(self.ratings)
        if len(self.spread_curves) != n_ratings:
            raise ValueError("spread_curves must align with ratings")
        if len(self.idio_std_bps) != n_ratings or len(self.spread_widen_bps) != n_ratings:
            raise ValueError("per-rating spread parameters must align with ratings")
        if len(self.sectors) < 1 or len(self.sector_effect_bps) != len(self.sectors):
            raise ValueError("sector_effect_bps must align with sectors")
        if len(self.seniorities) < 1 or len(self.seniority_effect_bps) != len(self.seniorities):
            raise ValueError("seniority_effect_bps must align with seniorities")

    @staticmethod
    def _check_probs(name: str, probs: tuple[float, ...], expected: int) -> None:
        if len(probs) != expected:
            raise ValueError(f"{name} has the wrong length")
        if any(p < 0.0 for p in probs):
            raise ValueError(f"{name} must be non-negative")
        total = float(sum(probs))
        if abs(total - 1.0) > 1e-12:
            raise ValueError(f"{name} must sum to 1 (got {total})")
