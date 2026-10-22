# autodrive-pipeline

A multi-sensor autonomous-driving data pipeline on nuScenes, with a PyTorch data-loader benchmark (Parquet / WebDataset / Lance, on local disk vs S3) and scenario mining (structured features + CLIP search, stratified training mixes).

**Status:** M0 (setup). Numbers will appear here as milestones land.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Setup (WSL2): [docs/SETUP.md](docs/SETUP.md)
- Reading guide: [docs/READING.md](docs/READING.md)

## Layout
| Path | What |
|---|---|
| `autodrive/` | Frames, transforms, time sync (pure, tested) |
| `ingest/` | Dagster project: dlt metadata load, dbt models (`ingest/dbt/`), sensor assets |
| `formats/` | Writers and readers per storage format |
| `bench/` | Data-loader benchmark harness, configs, results |
| `mining/` | Scenario features, embeddings, search, sampling |
| `scripts/` | One-off tools (`check_env.py`) |

## Data
Uses [nuScenes](https://www.nuscenes.org) (CC BY-NC-SA 4.0), which isn't included. Download it yourself and set `NUSCENES_ROOT` in `.env`.
