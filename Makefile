.PHONY: install test run bench tune api lint data baseline eval docker-build docker-run

UV ?= uv
IMAGE ?= yubi

install:
	$(UV) sync --frozen --all-groups --python 3.11

test:
	$(UV) run pytest

# Full pipeline with the quick benchmark (well under 3 minutes).
run:
	$(UV) run yubival run-all

# Same pipeline with the full benchmark repeat counts.
bench:
	$(UV) run yubival run-all --bench full

# Re-run the seed-43 development tuning (writes reports/tuning.csv).
tune:
	$(UV) run yubival tune

# Serve the API on http://127.0.0.1:8000 (needs artifacts/model.joblib from `make run`).
api:
	$(UV) run yubival serve --host 127.0.0.1 --port 8000

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests
	$(UV) run mypy src tests

data:
	$(UV) run python -m yubival.data.generator

baseline:
	$(UV) run python -m yubival.models.run_baseline

eval:
	$(UV) run python -m yubival.eval.report

# If TLS MITM requires a host CA: docker build --secret id=extra_ca,src=<root-ca.pem> -t $(IMAGE) .
docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm $(IMAGE)
