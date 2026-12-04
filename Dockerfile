# Reproducible image: pinned base, pinned uv, dependencies from uv.lock only.
FROM python:3.11.18-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /bin/

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_SYSTEM_CERTS=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:${PATH}" \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

# Build-time only: tolerate slow links.
ARG UV_HTTP_TIMEOUT=300
ARG UV_CONCURRENT_DOWNLOADS=4

WORKDIR /app

COPY pyproject.toml uv.lock .python-version README.md ./
# Optional extra CA (required=false): used only if present. See README Troubleshooting.
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    if [ -s /run/secrets/extra_ca ]; then \
        cat /etc/ssl/certs/ca-certificates.crt /run/secrets/extra_ca > /tmp/ca.pem; \
        export SSL_CERT_FILE=/tmp/ca.pem; \
    fi \
    && uv sync --frozen --no-install-project --system-certs \
    && rm -f /tmp/ca.pem

COPY src/ src/
COPY tests/ tests/
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    if [ -s /run/secrets/extra_ca ]; then \
        cat /etc/ssl/certs/ca-certificates.crt /run/secrets/extra_ca > /tmp/ca.pem; \
        export SSL_CERT_FILE=/tmp/ca.pem; \
    fi \
    && uv sync --frozen --system-certs \
    && rm -f /tmp/ca.pem

RUN useradd --create-home --uid 10001 app \
    && mkdir -p data reports artifacts \
    && chown app:app data reports artifacts
USER app

# Writes data/, artifacts/model.joblib and reports/ under /app and prints their paths.
CMD ["yubival", "run-all"]
