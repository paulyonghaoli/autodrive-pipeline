# M3: full nuScenes trainval ingest

The M1 pipeline (dlt → DuckDB → dbt → time sync) run unchanged on nuScenes trainval, plus
the new box model, marts and detection index. Run 2026-10-30, RTX 5090 laptop, 32 GB WSL2 VM.
Database: `$DATA_OUT/trainval.duckdb` (1.4 GB).

| | mini (M1) | trainval |
|---|---|---|
| scenes | 10 | 850 (Boston + Singapore, 383 in Singapore) |
| sensor captures (`int_sensor_frames`) | 31,206 | 2,631,083 |
| keyframes | 404 | 34,149 |
| scored boxes (10 detection classes) | 18,364 | 1,132,409 |
| dlt load of the JSON (sample_data.json 1.35 GB) | ~80 s with dbt | 11 min 13 s, peak RSS 12.0 GB |
| dbt models + tests | | 11 s; 66 tests pass |
| time sync over all LIDAR_TOP sweeps | | 3 min 2 s (331,886 sweeps) |
| detection index | 0.4 s | 21 s; 889 keyframes near a scene start have < 10 sweeps |

## Camera trigger offsets hold across all 850 scenes

| Camera | offset, mini | offset, trainval | residual p50 / p95 / max (trainval) | keyframe agreement |
|---|---|---|---|---|
| CAM_FRONT_LEFT | −43.1 ms | −43.5 ms | 0.79 / 2.23 / 9.8 ms | 100% |
| CAM_FRONT | | −35.9 ms | 0.79 / 2.24 / 9.8 ms | 100% |
| CAM_FRONT_RIGHT | | −27.9 ms | 0.75 / 2.19 / 9.9 ms | 100% |
| CAM_BACK_RIGHT | | −20.3 ms | 0.75 / 2.18 / 9.9 ms | 100% |
| CAM_BACK | | −10.7 ms | 0.78 / 2.22 / 9.9 ms | 100% |
| CAM_BACK_LEFT | −0.5 ms | −0.9 ms | 0.78 / 2.24 / 9.8 ms | 100% |

One fixed offset per camera, estimated over 34,149 keyframes, matches every keyframe's
official camera pairing in both cities. The p95 residual is 2.2 ms (mini: 2.6 ms). Each
camera has its own exposure on 59% of sweeps (12 Hz vs 20 Hz), as in mini. Radars stay
free-running: 98.2–99.6% matched within 40 ms, p50 ~18 ms.

## What broke at scale
- **Nothing in the data.** The same SQL, sync rule and transforms ran on 85× the rows, and
  the dbt tests passed. The M1 design (content-hashed versions, per-scene partitions,
  intermediate tables) needed no change.
- **The dlt load is the slow, memory-hungry step:** `json.loads` of the whole 1.35 GB file,
  then row-by-row normalization in one Python process. 12 GB peak on a 32 GB VM is fine
  here; on a smaller machine or a bigger dataset, stream the JSON (the M1 note) or load it
  with DuckDB's own `read_json` and keep dlt for API sources.
- **Operational traps:**
  - The Dagster CLI loads `./.env` over the shell environment, so the first "trainval"
    run silently re-ingested mini. Datasets are now switched by pointing `.env` at
    `.env.mini` or `.env.trainval` (docs/SETUP.md).
  - Adding dbt models while a run was in progress failed that run's dbt step: Dagster had
    loaded the old manifest.
  - dlt pipeline state was shared by name across databases; it's now kept per DuckDB file.
- **Downloading 10 blobs in parallel in a browser saturated the connection** and stalled
  everything at 87 GB. The blobs are public URLs, so `scripts/download_trainval.sh` fetches
  2 at a time, rate-capped and resumable.
