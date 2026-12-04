# Illiquid Asset Valuation & Uncertainty Calibration

Yubi Engineering Campus Challenge — Problem 2.

## One-command run

Works on any OS with Docker:

```bash
docker build -t yubi .
docker run --rm yubi
```

On Linux / macOS with Make:

```bash
make run
```

On Windows (or without Make):

```bash
uv run yubival run-all
```

Expected wall time: about 30–70 seconds on a laptop CPU (quick benchmark mode). Full benchmarks: `make bench` or `uv run yubival run-all --bench full`.

## Prerequisites

- Python 3.11 and [uv](https://docs.astral.sh/uv/)
- Optional: Docker Desktop; GNU Make (or run the `uv run …` commands from the Makefile by hand)

```bash
make install   # uv sync --frozen --all-groups
make test      # pytest
```

## Architecture

```mermaid
flowchart LR
  G[Market generator] --> F[Point-in-time features]
  F --> Q[LightGBM quantile regressors]
  Q --> C[Conformal calibration<br/>rolling CQR + ACI]
  C --> P[Spread to clean price]
  P --> Out[API / CLI / reports]
```

Synthetic bonds, risk-free curves and noisy trades feed point-in-time features (only prints dated strictly before `as_of`). Seven LightGBM quantile models predict spread bands. Rolling CQR recomputes the conformal correction from recent labelled scores; ACI adapts the miscoverage level online. Spreads map to clean prices with interval ends swapped. The trained artifact is served by FastAPI / the CLI and summarised in `reports/`.

## Execution flow

1. `yubival run-all` (default for `make run` / Docker)  
   generate data → features → train & save `artifacts/model.joblib` → evaluate & plots → quick benchmarks → `reports/report.md`, `metrics.json`, `benchmarks.json`
2. `yubival value …` values one bond against the saved artifact  
3. `yubival serve` starts the HTTP API (loads the artifact once)

Demo UI: run `uv run yubival serve` and open http://localhost:8000

## Repo layout

```
src/yubival/
  data/          seeded market generator
  pricing/       day-count, schedule, scalar + vectorized pricer
  features/      point-in-time features and splits
  models/        CQR, rolling CQR, ACI, training, tuning
  eval/          metrics, plots, report
  api/           FastAPI app + Valuer
  bench/         latency / throughput
  cli.py         yubival entry point
  pipeline.py    run-all orchestration
tests/           unit, edge, API, out-of-sample
reports/         generated metrics and figures
artifacts/       trained model (git-ignored)
```

## Tests

```bash
make test
# or: uv run pytest -q
```

## API example

```bash
make run          # trains and writes artifacts/model.joblib
make api          # http://127.0.0.1:8000
```

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/value \
  -H "content-type: application/json" \
  -d '{
    "rating": "BBB",
    "sector": "Industrials",
    "coupon": 0.05,
    "maturity_date": "2030-06-15",
    "frequency": 2,
    "day_count": "30/360",
    "callable": false,
    "issuer_id": "NEW-ISSUER",
    "as_of": "2023-11-27"
  }'
```

Default calibration is ACI on rolling CQR scores (`calibration_method` may be omitted or set to `"ACI"` / `"rolling-CQR"`). Batch: `POST /value/batch` with up to 10,000 bonds.

## Outputs

| Path | Contents |
|---|---|
| `reports/report.md` | Metrics, regime table, diagnosis, benchmarks, plots |
| `reports/metrics.json` | Machine-readable evaluation |
| `reports/benchmarks.json` | Latency, throughput, environment, repeat counts |
| `reports/*.png` | Five evaluation figures |
| `artifacts/model.joblib` | Deployable model + public market inputs |
| `data/generated/*.parquet` | Bonds, trades, curves, ground truth |

## Makefile targets

| Target | Action |
|---|---|
| `install` | Sync deps from `uv.lock` |
| `test` | pytest |
| `run` | `yubival run-all` (quick bench) |
| `bench` | `yubival run-all --bench full` |
| `api` | Serve on port 8000 |
| `docker-build` / `docker-run` | Build and run the image |

## Troubleshooting

**Docker build fails with TLS / certificate errors** (corporate proxy or antivirus that intercepts HTTPS):

```bash
docker build --secret id=extra_ca,src=/path/to/root-ca.pem -t yubi .
```

The Dockerfile mounts secret `extra_ca` with `required=false`, so a plain `docker build -t yubi .` succeeds on a normal Linux machine with internet access. The CA is used only when the secret is present and is not kept in the image. Do not commit certificate files.
