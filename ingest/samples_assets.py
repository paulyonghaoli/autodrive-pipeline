"""Versioned training samples: the M1 output that M2's format writers and loaders consume.

Layout ($DATA_OUT/samples/):
    <version>/manifest.json                  written last; its presence = version complete
    <version>/scenes/<scene>/samples.parquet one row per LIDAR_TOP sweep
    <version>/scenes/<scene>/lidar/<sample_id>.npy
    <version>/scenes/<scene>/scene.json      per-scene counts and content hashes
    latest -> <version>                       updated atomically after the manifest

Design choices:
- One sample = one lidar sweep (keyframes *and* sweeps: ~10x the data, which M2 needs).
- Points are stored in the ego frame at the lidar timestamp, float32. Not the global
  frame: coordinates there reach ~1.7 km, where float32 resolves ~0.1 mm (the devkit's
  precision loss in M1 step 3). Ego-frame values are < ~100 m.
- Each camera carries T_cam_ego: ego(at lidar time) → camera, with ego-motion
  compensation already folded in. A consumer projects with one matmul and K; nobody
  downstream has to know about poses at two timestamps.
- Camera images are referenced (path under NUSCENES_ROOT), not copied: the source is
  immutable and M2's writers embed the bytes per format anyway. Radars are referenced
  as metadata only for now.
- Partitioned by scene, so one scene can be rebuilt or backfilled alone. A scene is
  written to <scene>.partial and renamed into place, so a crash never leaves a
  half-written scene that a later run mistakes for complete.
"""

import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from dagster import (
    AssetExecutionContext,
    BackfillPolicy,
    DataVersion,
    MaterializeResult,
    MetadataValue,
    StaticPartitionsDefinition,
    asset,
)

from autodrive.frames import apply, lidar_to_camera, se3
from autodrive.nuscenes_io import LIDAR_FIELDS, load_lidar
from autodrive.versioning import (
    VERSION_LENGTH,
    canonical_json,
    fingerprint_files,
    sha256_bytes,
    sha256_file,
    version_of,
)
from ingest import metadata
from ingest.metadata import duckdb_path
from ingest.sync_assets import synced_frames

REPO = Path(__file__).parents[1]
# Code whose changes change the bytes of the output, so it's part of the version
CODE_PATHS = ["autodrive", "ingest/metadata.py", "ingest/sync_assets.py",
              "ingest/samples_assets.py", "ingest/dbt/models", "ingest/dbt/macros"]
SCHEMA_VERSION = 1
CONFIG = {
    "reference_channel": "LIDAR_TOP",
    "point_frame": "ego_at_lidar_timestamp",
    "point_fields": list(LIDAR_FIELDS),
    "point_dtype": "float32",
    "camera_extrinsic": "T_cam_ego, ego-motion compensated, row-major 4x4",
}


def _scene_names() -> list[str]:
    path = metadata.metadata_dir() / "scene.json"
    return sorted(s["name"] for s in json.loads(path.read_text())) if path.exists() else []


scene_partitions = StaticPartitionsDefinition(_scene_names())


def samples_root() -> Path:
    return Path(os.environ["DATA_OUT"]) / "samples"


def _code_files() -> list[Path]:
    files = []
    for rel in CODE_PATHS:
        p = REPO / rel
        files += [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts] \
            if p.is_dir() else [p]
    return files


def version_inputs(con) -> dict:
    """Everything that determines the output bytes. Same dict → same version."""
    meta_dir = metadata.metadata_dir()
    return {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "nuscenes_version": meta_dir.name,
            "metadata": fingerprint_files(meta_dir.glob("*.json"), meta_dir),
        },
        "code": fingerprint_files(_code_files(), REPO),
        # The sync contract this dataset was built against (offsets, modes, tolerances)
        "upstream_sync": con.execute(
            "select * from sync.trigger_offsets order by channel").fetchall(),
        "config": CONFIG,
    }


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _pose(row: dict, prefix: str) -> np.ndarray:
    return se3([row[f"{prefix}_tx"], row[f"{prefix}_ty"], row[f"{prefix}_tz"]],
               [row[f"{prefix}_qw"], row[f"{prefix}_qx"], row[f"{prefix}_qy"], row[f"{prefix}_qz"]])


def _rows(con, sql: str, params: list) -> list[dict]:
    cur = con.execute(sql, params)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


LIDAR_SQL = """
select f.sample_data_token as sample_id, f.scene_name, f.scene_token, f.timestamp_us,
       f.is_key_frame, f.sample_token, f.filename,
       c.tx as lc_tx, c.ty as lc_ty, c.tz as lc_tz,
       c.qw as lc_qw, c.qx as lc_qx, c.qy as lc_qy, c.qz as lc_qz,
       p.tx as lp_tx, p.ty as lp_ty, p.tz as lp_tz,
       p.qw as lp_qw, p.qx as lp_qx, p.qy as lp_qy, p.qz as lp_qz
from intermediate.int_sensor_frames f
join staging.stg_calibrated_sensor c using (calibrated_sensor_token)
join staging.stg_ego_pose p using (ego_pose_token)
where f.channel = 'LIDAR_TOP' and f.scene_name = ?
order by f.timestamp_us
"""

# Every other channel's chosen frame per sweep, with what's needed to build T_cam_ego
MATCH_SQL = """
select s.ref_token, s.channel, o.sync_mode, s.cand_token, s.dt_us, s.residual_us,
       s.within_tolerance, f.filename, f.width, f.height, c.camera_intrinsic,
       c.tx as cc_tx, c.ty as cc_ty, c.tz as cc_tz,
       c.qw as cc_qw, c.qx as cc_qx, c.qy as cc_qy, c.qz as cc_qz,
       p.tx as cp_tx, p.ty as cp_ty, p.tz as cp_tz,
       p.qw as cp_qw, p.qx as cp_qx, p.qy as cp_qy, p.qz as cp_qz
from sync.synced_frames s
join sync.trigger_offsets o using (channel)
join intermediate.int_sensor_frames f on f.sample_data_token = s.cand_token
join staging.stg_calibrated_sensor c on c.calibrated_sensor_token = f.calibrated_sensor_token
join staging.stg_ego_pose p on p.ego_pose_token = f.ego_pose_token
join intermediate.int_sensor_frames ref on ref.sample_data_token = s.ref_token
where ref.scene_name = ?
order by s.ref_token, s.channel
"""

CAMERA_TYPE = pa.struct([
    ("channel", pa.string()), ("sample_data_token", pa.string()), ("image_path", pa.string()),
    ("width", pa.int32()), ("height", pa.int32()),
    ("K", pa.list_(pa.float64(), 9)), ("T_cam_ego", pa.list_(pa.float64(), 16)),
    ("dt_us", pa.int64()), ("residual_us", pa.int64()), ("own_exposure", pa.bool_()),
])
RADAR_TYPE = pa.struct([
    ("channel", pa.string()), ("sample_data_token", pa.string()), ("file_path", pa.string()),
    ("dt_us", pa.int64()), ("within_tolerance", pa.bool_()),
])
SAMPLE_SCHEMA = pa.schema([
    ("sample_id", pa.string()), ("scene_name", pa.string()), ("scene_token", pa.string()),
    ("timestamp_us", pa.int64()), ("is_key_frame", pa.bool_()), ("sample_token", pa.string()),
    ("lidar_path", pa.string()), ("n_points", pa.int32()), ("lidar_sha256", pa.string()),
    ("T_global_ego", pa.list_(pa.float64(), 16)),
    ("cameras", pa.list_(CAMERA_TYPE)), ("radars", pa.list_(RADAR_TYPE)),
])


def _build_scene(con, scene: str, out: Path) -> dict:
    """Write one scene into `out` (a .partial dir). Returns its scene.json content."""
    root = Path(os.environ["NUSCENES_ROOT"])
    (out / "lidar").mkdir(parents=True)
    matches: dict[str, list[dict]] = {}
    for m in _rows(con, MATCH_SQL, [scene]):
        matches.setdefault(m["ref_token"], []).append(m)

    rows = []
    for lid in _rows(con, LIDAR_SQL, [scene]):
        T_global_ego = _pose(lid, "lp")
        raw = load_lidar(root / lid["filename"])
        pts = raw.copy()
        pts[:, :3] = apply(_pose(lid, "lc"), raw[:, :3].astype(np.float64))
        data = np.ascontiguousarray(pts, dtype=np.float32)
        rel = f"lidar/{lid['sample_id']}.npy"
        np.save(out / rel, data)

        cameras, radars = [], []
        for m in matches.get(lid["sample_id"], []):
            if m["sync_mode"] == "triggered":  # cameras
                T_cam_ego = lidar_to_camera(np.eye(4), T_global_ego, _pose(m, "cp"), _pose(m, "cc"))
                cameras.append({
                    "channel": m["channel"], "sample_data_token": m["cand_token"],
                    "image_path": m["filename"], "width": m["width"], "height": m["height"],
                    "K": np.asarray(m["camera_intrinsic"]).ravel().tolist(),
                    "T_cam_ego": T_cam_ego.ravel().tolist(),
                    "dt_us": m["dt_us"], "residual_us": m["residual_us"],
                    "own_exposure": m["within_tolerance"],
                })
            else:
                radars.append({
                    "channel": m["channel"], "sample_data_token": m["cand_token"],
                    "file_path": m["filename"], "dt_us": m["dt_us"],
                    "within_tolerance": m["within_tolerance"],
                })
        rows.append({
            "sample_id": lid["sample_id"], "scene_name": scene, "scene_token": lid["scene_token"],
            "timestamp_us": lid["timestamp_us"], "is_key_frame": lid["is_key_frame"],
            "sample_token": lid["sample_token"], "lidar_path": rel, "n_points": len(data),
            "lidar_sha256": sha256_bytes(data.tobytes()),
            "T_global_ego": T_global_ego.ravel().tolist(),
            "cameras": cameras, "radars": radars,
        })

    pq.write_table(pa.Table.from_pylist(rows, schema=SAMPLE_SCHEMA), out / "samples.parquet",
                   compression="zstd")
    content = sha256_bytes(canonical_json({
        "samples_parquet": sha256_file(out / "samples.parquet"),
        "lidar": sorted(r["lidar_sha256"] for r in rows),
    }))
    return {
        "scene": scene, "samples": len(rows),
        "keyframes": sum(r["is_key_frame"] for r in rows),
        "lidar_points": sum(r["n_points"] for r in rows),
        "own_exposure_rate": float(np.mean([c["own_exposure"] for r in rows for c in r["cameras"]])),
        "content_sha256": content,
    }


@asset(
    deps=[synced_frames],
    partitions_def=scene_partitions,
    backfill_policy=BackfillPolicy.single_run(),
    group_name="samples",
)
def training_samples(context: AssetExecutionContext) -> MaterializeResult:
    """Per-scene training samples under $DATA_OUT/samples/<version>/scenes/<scene>/."""
    built, reused = [], []
    with duckdb.connect(str(duckdb_path()), read_only=True) as con:
        version = version_of(version_inputs(con))[:VERSION_LENGTH]
        scenes_dir = samples_root() / version / "scenes"
        for scene in context.partition_keys:
            final = scenes_dir / scene
            if (final / "scene.json").exists():
                reused.append(scene)
                continue
            partial = scenes_dir / f"{scene}.partial"
            shutil.rmtree(partial, ignore_errors=True)  # leftovers of a crashed run
            info = _build_scene(con, scene, partial)
            (partial / "scene.json").write_text(json.dumps(info, indent=2))
            shutil.rmtree(final, ignore_errors=True)
            os.replace(partial, final)  # atomic on one filesystem
            built.append(scene)
            context.log.info(f"{scene}: {info['samples']} samples")

    return MaterializeResult(
        data_version=DataVersion(version),
        metadata={"dataset_version": version, "built": built, "reused": reused,
                  "path": MetadataValue.path(str(scenes_dir))},
    )


@asset(deps=[training_samples], group_name="samples")
def dataset_manifest(context: AssetExecutionContext) -> MaterializeResult:
    """Publish a version: manifest.json (only once every scene exists), then `latest`."""
    with duckdb.connect(str(duckdb_path()), read_only=True) as con:
        inputs = version_inputs(con)
    full = version_of(inputs)
    version = full[:VERSION_LENGTH]
    vdir = samples_root() / version
    scenes = scene_partitions.get_partition_keys()
    missing = [s for s in scenes if not (vdir / "scenes" / s / "scene.json").exists()]
    if missing:
        raise RuntimeError(f"version {version} is incomplete; build training_samples for {missing}")

    per_scene = [json.loads((vdir / "scenes" / s / "scene.json").read_text()) for s in scenes]
    nbytes = sum(f.stat().st_size for f in vdir.rglob("*") if f.is_file())
    manifest = {
        "dataset_version": version,
        "version_sha256": full,
        "inputs": inputs,
        "provenance": {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        },
        "schema": {
            "samples.parquet": str(SAMPLE_SCHEMA),
            "lidar/*.npy": f"(n_points, {len(LIDAR_FIELDS)}) float32: {', '.join(LIDAR_FIELDS)}",
        },
        "totals": {
            "scenes": len(per_scene),
            "samples": sum(s["samples"] for s in per_scene),
            "keyframes": sum(s["keyframes"] for s in per_scene),
            "lidar_points": sum(s["lidar_points"] for s in per_scene),
            "bytes": nbytes,
        },
        "scenes": per_scene,
        "content_sha256": sha256_bytes(canonical_json([s["content_sha256"] for s in per_scene])),
    }
    tmp = vdir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, default=str))
    os.replace(tmp, vdir / "manifest.json")

    latest, tmp_link = samples_root() / "latest", samples_root() / "latest.tmp"
    tmp_link.unlink(missing_ok=True)
    tmp_link.symlink_to(version)
    os.replace(tmp_link, latest)  # readers see the old or the new version, never neither

    return MaterializeResult(
        data_version=DataVersion(version),
        metadata={"dataset_version": version, **manifest["totals"],
                  "git_dirty": manifest["provenance"]["git_dirty"],
                  "manifest": MetadataValue.path(str(vdir / "manifest.json"))},
    )
