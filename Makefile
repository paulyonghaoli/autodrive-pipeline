.PHONY: setup check s3-up s3-down test lint dbt-parse dagster devkit-notebook devkit-fixtures ingest bench mine

# .env feeds make targets too (dbt reads DUCKDB_PATH from the environment)
-include .env
export

DBT_DIRS := --project-dir ingest/dbt --profiles-dir ingest/dbt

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

dbt-parse:        ## build the dbt manifest Dagster loads
	uv run dbt parse --quiet $(DBT_DIRS)

dagster: dbt-parse ## Dagster UI on http://localhost:3000
	uv run dagster dev -m ingest.definitions

DEVKIT := uv run --isolated --no-project --python 3.11 --with nuscenes-devkit

devkit-notebook:  ## Jupyter with nuscenes-devkit, isolated from the project env (numpy<2)
	$(DEVKIT) --with jupyterlab jupyter lab --notebook-dir docs/notes

devkit-fixtures:  ## reference projections from the devkit, for the golden test
	$(DEVKIT) python scripts/make_devkit_fixtures.py

ingest: dbt-parse ## M1: dlt raw load, then dbt staging models + tests
	uv run dagster asset materialize -m ingest.definitions --select '*'

# Filled in by later milestones

bench:
	@echo "M2: not built yet"

mine:
	@echo "M3: not built yet"
