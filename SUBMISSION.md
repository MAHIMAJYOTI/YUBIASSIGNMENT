Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

Candidate Name: Mahima Jyoti

Institution & Roll Identifier: VIT | 23BAI10470

GitHub Repository Link: https://github.com/MAHIMAJYOTI/YUBIASSIGNMENT

Target Commit Hash: 228f0518a7e48afcf5f5205215363ee22fd52f13
## 1 Problem Definition

Value illiquid corporate bonds with uncertainty: given static terms and an as-of date, return a point spread/price and nested 80/90/95% intervals when the bond rarely trades and the market can jump. Labels are latent true spreads; models may use only information known at valuation time.

## 2 Solution Approach

**User path.** Generate a seeded market → build point-in-time features → fit LightGBM quantiles on train → conformalize with rolling scores and ACI → map spreads to clean prices → serve via CLI/API and write reports.

**Trade-offs.** (1) Predict **spread**, not price: price mixes curve and credit; the RF curve is treated as known. (2) **Static CQR** under-covers after a regime shock (test 90% post-shock 0.332); **rolling CQR + ACI** restores coverage. (3) Window/gamma/slack chosen on a **separate development market (seed 43)**, never on seed 42. (4) Default API method is ACI on rolling scores; static and plain rolling remain for comparison.

## 3 User Interface Design

- **CLI:** `yubival run-all`, `yubival value --rating BBB --sector … --maturity … --coupon … --as-of …`, `yubival serve`.
- **API:** `GET /health`; `POST /value` and `POST /value/batch` (≤10 000) with rating, sector, seniority, coupon, maturity, frequency, day_count, callable, issuer_id, as_of. Response: point_price, point_spread_bps, nested spread/price intervals, liquidity_bucket, n_comparables, calibration_method, model_version. Invalid input → 422 naming the field. Artifact loaded once at startup.
Demo UI: run `yubival serve` and open http://localhost:8000 — a form with preset scenarios (AAA, CCC, unknown issuer, long maturity, invalid input) shows point price/spread, nested 80/90/95% interval bars with a price/spread toggle, liquidity and comparables, and a compare panel showing how interval width changes across scenarios.

## 4 System Architecture & Technical Approach

**Spread model.** Latent credit spread over a Nelson–Siegel RF curve; generator applies a parallel curve shift and rating-dependent widening at 80% of the timeline.

**Quantiles.** For α ∈ {0.20, 0.10, 0.05}, LightGBM fits τ ∈ {α/2, 1−α/2, 0.5}; row-wise sorting enforces non-crossing.

**CQR.** Score E = max(q_lo − y, y − q_hi); Q = ceil((n+1)(1−α))/n-th score (Romano et al.). Mondrian Q by liquidity bucket (≥30 rows else pooled).

**Rolling + ACI.** For date d, scores from labels with d−W ≤ as_of < d (W=7). ACI: α_{t+1} = clip(α_t + γ(α − err_t), 0.001, 0.5), γ=0.05; Q uses max(α_min, α_t − slack) with slack=0.03 (tuned on seed 43).

**Price map.** Clean price decreases in spread → price_lower = P(s_upper), price_upper = P(s_lower).

**Why LightGBM / splits.** Fast deterministic pinball fits; time split (50/20/30) puts the shock in test; 15% issuer holdout tests unseen names.

## 5 Invariants, Concurrency & Edge Conditions

No lookahead (trade_date < as_of); ACI updates once per date; intervals nest and contain the point; price coverage equals spread coverage. Edges covered in tests: zero history, new issuer, short maturity, zero coupon, CCC, negative RF rates, fat-finger prints, 10 000-bond batch, NaN coupon → 422.

## 6 Empirical Benchmarks

Environment: 12th Gen Intel i5-12500H, 16 logical cores, 15.7 GB RAM, Windows 10.0.26300, Python 3.11.4, LightGBM 4 threads. Seed 42. Default = rolling_cqr_aci.

| Model (test) | MAE bps | Cov 80/90/95 | Width 90 bps |
|---|---|---|---|
| Matrix baseline | 82.15 | 0.564 / 0.661 / 0.725 | 161.1 |
| Static CQR | 52.75 | 0.419 / 0.520 / 0.610 | 70.7 |
| Rolling CQR | 52.75 | 0.783 / 0.882 / 0.933 | 273.2 |
| **Default (ACI+rolling)** | **52.75** | **0.810 / 0.909 / 0.959** | **320.3** |

Default vs 3σ floors on all 46 497 test rows: 0.810≥0.794, 0.909≥0.896, 0.959≥0.947 (meets all). Static CQR post-shock 90% = 0.332; default post-shock 90% = 0.901. Latency (quick bench, 50 repeats): single-bond p50 26.0 ms; API p50 37.6 ms; 10 000-bond batch median 3.34 s (≈2997 bonds/s). `yubival run-all` wall ≈64 s local / 30.6 s in Docker. Out-of-sample seed 777 (frozen LightGBM, recalibrate on new labels): default coverage 0.812 / 0.911 / 0.960 on 9735 test rows (floors 0.788 / 0.891 / 0.943); MAE 65.45 bps.

## 7 Trade-offs & Scalability

Bottlenecks: LightGBM predict over large panels; per-date conformal loops; 10 k pricing grids. At 10× bonds/requests: batch vectorization already helps; next steps are caching boosters in shared memory, coarser as-of strides for training, and optional GPU LightGBM. Wider post-shock intervals trade sharpness for coverage; CCC and illiquid buckets remain harder (default 90% CCC coverage 0.650).

## 8 AI Assistance Audit Log

Tools: Cursor agent (Composer) for implementation; FastAPI TestClient / uv / Docker for verification.

1. **Float associativity (Phase 1):** treated yield−RF−spread as bitwise 0; fixed with 1e−12 tolerance.  
2. **Vectorized sum lookahead (Phase 2):** batch width changed past spreads by ~1e−13; fixed column-by-column row sums.  
3. **httpx2 pin (Phase 5):** Starlette’s TestClient prefers `httpx2`; pinned `httpx2==2.17.1` (not classical `httpx`) and regenerated the lock.
