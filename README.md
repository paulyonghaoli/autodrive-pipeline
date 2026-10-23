# autodrive-pipeline

A multi-sensor autonomous-driving data pipeline on nuScenes, with a PyTorch data-loader benchmark (Parquet / WebDataset / Lance, on local disk vs S3) and scenario mining (structured features + CLIP search, stratified training mixes).

**Status:** M1 (ingest) done. M2 (data-loader benchmark) next.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Setup (WSL2): [docs/SETUP.md](docs/SETUP.md)
- Reading guide: [docs/READING.md](docs/READING.md)
- Hands-on tutorial (labs against this repo's data): [docs/TUTORIAL.md](docs/TUTORIAL.md)

## M1 results: multi-sensor ingest

nuScenes-mini: 10 scenes, 1 lidar, 6 cameras, 5 radars, 31,206 sensor frames. Every number below links to the file that produced it.

```
nuScenes JSON ──dlt──▶ DuckDB raw.* ──dbt──▶ staging / intermediate (67 data tests)
                                                  │
              time sync (per-sensor trigger offsets) ──▶ sync.* + report
                                                  │
     ego-frame lidar + compensated camera extrinsics ──▶ samples/<version>/ + manifest.json
```

| Result | Number | Source |
|---|---|---|
| Camera ↔ lidar sync, after removing each camera's trigger offset | p50 0.55 ms, p95 ≤ 2.6 ms, max 7.1 ms | [m1_sync.md](docs/results/m1_sync.md) |
| Camera trigger offsets (lidar fires each camera as it sweeps past) | −43.1 … −0.5 ms, ~8 ms apart, ~1.2 ms spread | [m1_sync.md](docs/results/m1_sync.md) |
| Lidar sweeps with their own camera exposure (12 Hz cameras, 20 Hz lidar) | 59% | [m1_sync.md](docs/results/m1_sync.md) |
| Radars (free-running): matched within 40 ms | 97.8–99.8%, p50 18 ms | [m1_sync.md](docs/results/m1_sync.md) |
| Lidar → camera projection vs nuscenes-devkit, 21 reference pairs | ≤ 0.06 px (the devkit's float32 rounding; emulated, it matches exactly) | [test_projection_devkit.py](tests/test_projection_devkit.py) |
| Cost of skipping ego-motion compensation, even on a correctly triggered frame | median 24 px (FRONT_LEFT, 43 ms) at ~5 m/s; 57 px above 8 m/s | [m1_projection.md](docs/results/m1_projection.md) |
| Published training set `d6d8195201f5` | 3,935 samples (404 keyframes), 136.6M points, 2.6 GB | `$DATA_OUT/samples/latest/manifest.json` |
| Re-run with unchanged inputs (including after committing) | same version, every scene reused | [samples_assets.py](ingest/samples_assets.py) |
| Tests | 75 pytest (incl. two devkit golden tests) + 67 dbt checks | `make test`, `make ingest` |

### What was learned
- **Nearest-timestamp matching is the wrong rule for nuScenes cameras.** The lidar triggers each camera at a fixed latency, so nearest-in-time often grabs the next exposure, which belongs to a different sweep. Plain nearest matching agreed with nuScenes' own keyframe pairing only 75% of the time on the front cameras (17% in one scene). Matching at `t_lidar + offset` gets 100%.
- **Being in sync doesn't mean being at the same moment.** A correctly triggered FRONT_LEFT frame is still 43 ms off the lidar timestamp. At city speeds, projecting without per-timestamp ego poses misplaces points by tens of pixels.
- **Store points in the ego frame, not the global frame.** Global coordinates reach ~1.7 km, where float32 resolves ~0.1 mm. That's the whole of the devkit's 0.06 px disagreement.
- **Sample the sweeps by hash, not every Nth.** Every 10th sweep aliases with the cameras' 5-sweep trigger cycle and picks the same phase every time.
- **Dataset versions are content hashes,** of the source metadata, the code, the upstream sync contract and the config. The git SHA is provenance only, so a README commit doesn't mint a new dataset.

### Reproduce
```bash
make setup s3-up check   # once; see docs/SETUP.md
make m1                  # dlt → dbt → sync → projection QA → samples → manifest
make devkit-fixtures     # reference projections for the golden tests
make test
```
Timings on an RTX 3060 laptop under WSL2 (~7 GB VM): `make ingest` ≈ 80 s, most of it the dlt load. The first `make samples` takes ≈ 5 min, almost all file I/O on a cold cache; a re-run that reuses everything takes ≈ 30 s, mostly Dagster start-up.

## Layout
| Path | What |
|---|---|
| `autodrive/` | Frames and transforms, time sync, versioning (pure, tested) |
| `ingest/` | Dagster project: dlt load, dbt models (`ingest/dbt/`), sync, projection QA, samples |
| `formats/` | Writers and readers per storage format (M2) |
| `bench/` | Data-loader benchmark harness, configs, results (M2) |
| `mining/` | Scenario features, embeddings, search, sampling (M3) |
| `scripts/` | Environment check, S3 init, devkit fixture generation |
| `labs/` | Tutorial lab code (e.g. the naive DataLoader baseline) |
| `docs/results/` | Generated reports, one per pipeline stage |

## Data
Uses [nuScenes](https://www.nuscenes.org) (CC BY-NC-SA 4.0), which isn't included. Download it yourself and set `NUSCENES_ROOT` in `.env`. Derived data (samples, QA images, fixtures) is written to `DATA_OUT`, outside the repo.
