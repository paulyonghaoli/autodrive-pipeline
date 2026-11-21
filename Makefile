.PHONY: report report-figures setup check s3-up s3-down test lint dbt-parse dagster devkit-notebook devkit-fixtures devkit-detection-fixtures ingest ingest-trainval samples m1 bench bench-plot mine detect-index detect-overfit detect detect-plot budget track track-eval track-report devkit-tracking-fixtures viewer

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

# The tracking eval needs motmetrics, which devkit 1.2.0's tracking code pins to 1.4.0
DEVKIT_TRACK := uv run --isolated --no-project --python 3.11 --with nuscenes-devkit==1.2.0 \
	--with motmetrics==1.4.0 --with "pandas<2.2" --with "numpy<2"

devkit-tracking-fixtures: ## noisy mini_val tracks scored by the devkit, for the tracking golden test
	$(DEVKIT_TRACK) python scripts/track_eval_devkit.py --fixture

devkit-detection-fixtures: ## devkit detection scores for the metric golden test, + detect/splits.json
	$(DEVKIT) python scripts/make_detection_fixtures.py

MATERIALIZE := uv run dagster asset materialize -m ingest.definitions

# Every raw table and dbt model, not just the upstream closure of the M1 assets: that closure
# needs 5 of the 13 dlt tables, but nuscenes_raw is one multi-asset that can't be subset, and
# dbt's relationship tests read staging models (stg_log, stg_ego_pose, ...) outside it.
# On a machine that had run before, the missing tables already existed and hid both.
INGEST_SELECT := group:raw or key:"staging/*" or key:"intermediate/*" \
	or +key:sync_report or +key:ego_motion_shift or +key:projection_mosaics

ingest: dbt-parse ## M1: raw load, dbt models + tests, time sync, projection QA
	$(MATERIALIZE) --select '$(INGEST_SELECT)'

# Partitioned by scene, so it can't share a run with the unpartitioned assets above.
# One run covers every scene (single-run backfill); finished scenes are reused.
samples: ## M1: versioned training samples for all scenes, then publish the manifest
	$(MATERIALIZE) --select training_samples --partition-range \
		"$$(uv run python -c 'from ingest.samples_assets import scene_partitions as p; k = p.get_partition_keys(); print(f"{k[0]}...{k[-1]}")')"
	$(MATERIALIZE) --select dataset_manifest

m1: ingest samples ## everything in M1, end to end

# Filled in by later milestones

# Suites in bench/suites.py; cold cache needs the drop-caches sudo rule (docs/SETUP.md).
# x16 needs `python -m formats.write --replicas 16`; the storage suite runs at x1 after s3-up
# and `python -m formats.upload parquet-zstd wds lance`.
SUITE ?= baseline
REPLICAS ?= 16
bench: ## M2: one suite, cold, 3 repeats, then its report (make bench SUITE=workers)
	uv run python -m bench.run $(SUITE) --repeats 3 --cache cold --replicas $(REPLICAS)
	uv run python -m bench.report $$(ls -t bench/results/$(SUITE)-cold-*.jsonl | head -1)

bench-plot: ## M2: the GPU-utilization-vs-step chart
	uv run python -m bench.plots

# M3 on full trainval (.env -> .env.trainval, docs/SETUP.md 6b): metadata, dbt models and
# marts, time sync and the detection index. No projection QA or samples: those are M1's, on mini.
TRAINVAL_SELECT := group:raw or key:"staging/*" or key:"intermediate/*" or key:"mart/*" \
	or +key:sync_report or key:detection_index

ingest-trainval: dbt-parse ## M3: 850 scenes, dlt -> dbt (+ tests) -> sync -> detection index (~25 min)
	$(MATERIALIZE) --select '$(TRAINVAL_SELECT)'

mine: ## M4: CLIP-embed every keyframe camera image, then the search evaluation table
	uv run python -m mining.embed
	uv run python -m mining.search

detect-index: ## M5: keyframe index (sweeps, transforms, ego-frame boxes) from $DUCKDB_PATH
	$(MATERIALIZE) --select 'key:"intermediate/int_keyframe_boxes" or key:detection_index'

detect-overfit: detect-index ## M5 done-check: one scene, no augmentation; should reach ~0.99 AP on cars
	uv run python -m detect.train --train scene-0061 --val scene-0061 --no-augment --steps 600 \
		--lr 2e-3 --log-every 100 --name overfit-0061

RUN ?= tv-baseline-700-split
STRIDE ?= split
detect: ## M5: train on all 700 train scenes, score on val; then slices and the failure gallery
	uv run python -m detect.train --train train --val val --epochs 20 --workers 12 \
		--log-every 500 --stride $(STRIDE) --name $(RUN)
	uv run python -m detect.report $(RUN)
	uv run python -m detect.gallery $(RUN) --out $(DATA_OUT)/gallery/$(RUN)

detect-plot: ## M5: per-class AP of the three heads chart in docs/results
	uv run python -m detect.plots

budget: ## M5: the 150-scene labeling-budget experiment, ~1.5 h (scripts/budget_experiment.sh)
	scripts/budget_experiment.sh $(DATA_OUT)/budget

# M9 tracking, on trainval: TRACKVAL_ROOT is the trainval dataset root (the devkit loads its
# metadata; .env may point at mini)
TRACKER ?= greedy
TRACKVAL_ROOT ?= $(HOME)/data/nuscenes-trainval
track: ## M9: run a tracker over $(RUN)'s val detections, then the devkit tracking eval
	uv run python -m track.run --detections $(RUN) --tracker $(TRACKER)
	$(MAKE) track-eval TRACKER=$(TRACKER)

track-eval: ## M9: official devkit tracking metrics + per-scene counts for $(TRACKER)
	$(DEVKIT_TRACK) python scripts/track_eval_devkit.py $(DATA_OUT)/track_runs/$(TRACKER)/results.json \
		--version v1.0-trainval --dataroot $(TRACKVAL_ROOT)

TRACK_RUNS ?= greedy kalman kalman-mh1 kalman-pos kalman-greedy kalman-detbox kalman-greedy-mh1
track-report: ## M9: scene-bootstrap intervals, paired differences, failure analysis and BEV gallery
	uv run python -m track.bootstrap $(TRACK_RUNS) --paired kalman,greedy --paired kalman-mh1,greedy \
		--paired kalman,kalman-pos --paired kalman-greedy,kalman --paired kalman-detbox,kalman \
		--paired kalman-greedy,greedy --paired kalman-greedy-mh1,greedy --json $(DATA_OUT)/track_runs/bootstrap-all.json
	NUSCENES_ROOT=$(TRACKVAL_ROOT) uv run python -m track.analysis greedy kalman \
		--gallery docs/results/tracking_gallery --json $(DATA_OUT)/track_runs/analysis.json

PORT ?= 8765
viewer: ## browse docs, data, keyframes (lidar + cameras), runs and search: http://localhost:$(PORT)
	uv run python -m viewer.server --port $(PORT)

report: ## the technical report: docs/report/report.pdf (needs tectonic; see docs/report/README.md)
	cd docs/report && tectonic --keep-logs report.tex

report-figures: ## redraw docs/report/figures from bench/results, docs/results and the detector runs
	uv run python docs/report/make_figures.py
