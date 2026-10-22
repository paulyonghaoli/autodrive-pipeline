.PHONY: setup check s3-up s3-down test lint dagster ingest bench mine

setup:            ## install all dependency groups
	uv sync --all-groups

check:            ## M0 done-check: CUDA, dataset path, local S3
	uv run python scripts/check_env.py

s3-up:            ## local S3 (SeaweedFS) + benchmark bucket
	docker compose up -d s3
	uv run python scripts/s3_init.py

s3-down:
	docker compose down

test:
	uv run pytest

lint:
	uv run ruff check .

dagster:          ## Dagster UI on http://localhost:3000
	uv run dagster dev -m ingest.definitions

# Filled in by later milestones
ingest:
	@echo "M1: not built yet"

bench:
	@echo "M2: not built yet"

mine:
	@echo "M3: not built yet"
