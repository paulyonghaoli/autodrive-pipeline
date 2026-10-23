"""Projection QA: lidar points drawn on the synced camera images, and a measurement of what
skipping ego-motion compensation would cost.

- projection_mosaics: per scene, one lidar keyframe on its 6 synced cameras (JPEGs in
  $DATA_OUT/qa/projection). A frame or quaternion bug is obvious here at a glance: points
  float off buildings, or the whole cloud is mirrored or rotated.
- ego_motion_shift: for a sample of synced (lidar, camera) pairs, project with and without
  compensation and record the median pixel shift. Writes qa.ego_motion_shift and
  docs/results/m1_projection.md.

Inputs come from DuckDB (calibration, poses, sync), files from NUSCENES_ROOT. Images go
to DATA_OUT only, never the repo (nuScenes isn't redistributable).
"""

import os
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
from dagster import AssetExecutionContext, MaterializeResult, MetadataValue, asset
from matplotlib import colormaps
from PIL import Image, ImageDraw

from autodrive.frames import apply, lidar_to_camera, project, se3
from autodrive.nuscenes_io import load_lidar
from ingest.metadata import duckdb_path
from ingest.sync_assets import synced_frames

# ~1 in 10 lidar sweeps, chosen by token hash. Not every 10th sweep: that aliases with the
# cameras' 5-sweep trigger cycle (12 Hz vs 20 Hz) and picks the same phase every time, so a
# whole scene lands in "own" or "neighbouring" exposure and the groups stop being comparable.
SAMPLE_1_IN = 10
REPORT_PATH = Path(__file__).parents[1] / "docs" / "results" / "m1_projection.md"
CAMERA_LAYOUT = [["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"],
                 ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]]


def _pose(row: dict, prefix: str) -> np.ndarray:
    return se3([row[f"{prefix}_tx"], row[f"{prefix}_ty"], row[f"{prefix}_tz"]],
               [row[f"{prefix}_qw"], row[f"{prefix}_qx"], row[f"{prefix}_qy"], row[f"{prefix}_qz"]])


def _project(row: dict, points: np.ndarray, compensate: bool = True):
    pose_lidar = _pose(row, "lp")
    T = lidar_to_camera(_pose(row, "lc"), pose_lidar,
                        _pose(row, "cp") if compensate else pose_lidar, _pose(row, "cc"))
    return project(apply(T, points), np.array(row["camera_intrinsic"]),
                   row["width"], row["height"])


# One row per (lidar sweep, triggered camera) with every transform the projection needs.
# lp/lc = lidar pose/calibration, cp/cc = camera pose/calibration.
PAIRS_SQL = """
with lidar as (
    select f.sample_data_token, f.scene_token, f.scene_name, f.filename, f.is_key_frame,
           f.timestamp_us, p.tx, p.ty, p.tz,
           -- ego speed from consecutive lidar poses
           sqrt(power(p.tx - lag(p.tx) over w, 2) + power(p.ty - lag(p.ty) over w, 2))
             / ((f.timestamp_us - lag(f.timestamp_us) over w) / 1e6) as speed_mps,
           f.timestamp_us as lidar_ts
    from intermediate.int_sensor_frames f
    join staging.stg_ego_pose p using (ego_pose_token)
    where f.channel = 'LIDAR_TOP'
    window w as (partition by f.scene_token order by f.timestamp_us)
)
select s.ref_token, s.channel, s.cand_token, s.dt_us, s.residual_us, s.within_tolerance,
       l.scene_name, l.is_key_frame, l.speed_mps, l.filename as lidar_file,
       lc.tx as lc_tx, lc.ty as lc_ty, lc.tz as lc_tz,
       lc.qw as lc_qw, lc.qx as lc_qx, lc.qy as lc_qy, lc.qz as lc_qz,
       lp.tx as lp_tx, lp.ty as lp_ty, lp.tz as lp_tz,
       lp.qw as lp_qw, lp.qx as lp_qx, lp.qy as lp_qy, lp.qz as lp_qz,
       cf.filename as cam_file, cf.width, cf.height, cc.camera_intrinsic,
       cc.tx as cc_tx, cc.ty as cc_ty, cc.tz as cc_tz,
       cc.qw as cc_qw, cc.qx as cc_qx, cc.qy as cc_qy, cc.qz as cc_qz,
       cp.tx as cp_tx, cp.ty as cp_ty, cp.tz as cp_tz,
       cp.qw as cp_qw, cp.qx as cp_qx, cp.qy as cp_qy, cp.qz as cp_qz
from sync.synced_frames s
join sync.trigger_offsets o using (channel)
join lidar l on l.sample_data_token = s.ref_token
join intermediate.int_sensor_frames lf on lf.sample_data_token = s.ref_token
join staging.stg_calibrated_sensor lc on lc.calibrated_sensor_token = lf.calibrated_sensor_token
join staging.stg_ego_pose lp on lp.ego_pose_token = lf.ego_pose_token
join intermediate.int_sensor_frames cf on cf.sample_data_token = s.cand_token
join staging.stg_calibrated_sensor cc on cc.calibrated_sensor_token = cf.calibrated_sensor_token
join staging.stg_ego_pose cp on cp.ego_pose_token = cf.ego_pose_token
where o.sync_mode = 'triggered' and {where}
order by l.scene_name, s.ref_token, s.channel
"""


def _pairs(con, where: str) -> list[dict]:
    cur = con.execute(PAIRS_SQL.format(where=where))
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _root() -> Path:
    return Path(os.environ["NUSCENES_ROOT"])


@asset(deps=[synced_frames], group_name="qa")
def ego_motion_shift(context: AssetExecutionContext) -> MaterializeResult:
    """Median pixel shift between compensated and uncompensated projection, per pair."""
    with duckdb.connect(str(duckdb_path())) as con:
        pairs = _pairs(con, f"hash(s.ref_token) % {SAMPLE_1_IN} = 0 and l.speed_mps is not null")
        cache: dict[str, np.ndarray] = {}
        out: dict[str, list] = {k: [] for k in [
            "ref_token", "channel", "dt_ms", "within_tolerance", "speed_mps",
            "n_points", "median_shift_px", "p95_shift_px"]}
        for row in pairs:
            if row["ref_token"] not in cache:
                cache = {row["ref_token"]:  # one sweep at a time: pairs are ordered by sweep
                         load_lidar(_root() / row["lidar_file"])[:, :3].astype(np.float64)}
            pts = cache[row["ref_token"]]
            good, naive = _project(row, pts), _project(row, pts, compensate=False)
            both = good.mask & naive.mask
            if both.sum() == 0:
                continue
            shift = np.linalg.norm(good.uv[both[good.mask]] - naive.uv[both[naive.mask]], axis=1)
            for k, v in [("ref_token", row["ref_token"]), ("channel", row["channel"]),
                         ("dt_ms", row["dt_us"] / 1000), ("within_tolerance", row["within_tolerance"]),
                         ("speed_mps", row["speed_mps"]), ("n_points", int(both.sum())),
                         ("median_shift_px", float(np.median(shift))),
                         ("p95_shift_px", float(np.percentile(shift, 95)))]:
                out[k].append(v)

        con.execute("create schema if not exists qa")
        con.register("shifts", pa.table(out))
        con.execute("create or replace table qa.ego_motion_shift as select * from shifts")
        summary = con.execute("""
            select channel,
                   case when within_tolerance then 'own exposure' else 'neighbouring exposure' end
                       as camera_frame,
                   count(*) as pairs,
                   round(median(abs(dt_ms)), 1) as median_abs_dt_ms,
                   round(median(speed_mps), 1) as median_speed_mps,
                   round(median(median_shift_px), 2) as median_shift_px,
                   round(quantile_cont(median_shift_px, 0.95), 2) as p95_shift_px,
                   -- fast-moving subset: where the shortcut hurts
                   round(median(median_shift_px) filter (speed_mps > 8), 2) as median_shift_px_over_8mps
            from qa.ego_motion_shift
            group by all order by camera_frame desc, median_abs_dt_ms desc
        """)
        names = [d[0] for d in summary.description]
        rows = summary.fetchall()

    md = "\n".join([
        "# M1 projection: cost of skipping ego-motion compensation",
        "",
        "Generated by the `ego_motion_shift` Dagster asset. For a sample of (LIDAR_TOP sweep,",
        "camera) pairs, lidar points are projected with the ego pose at each sensor's own",
        "timestamp (correct) and with the lidar's pose for both (the shortcut). Shift = pixel",
        "distance between the two, median over the points in the image. 'Own exposure' is the",
        "frame the lidar triggered (sync residual ≤ 10 ms); 'neighbouring' is the nearest other",
        "exposure, used when a sweep has no exposure of its own (12 Hz cameras, 20 Hz lidar).",
        "",
        "Correctness of the compensated path: matches nuscenes-devkit's map_pointcloud_to_image",
        "on 21 reference pairs to ≤ 0.06 px (tests/test_projection_devkit.py); the residual is",
        "the devkit's float32 storage, reproduced exactly by emulating it.",
        "",
        "| " + " | ".join(names) + " |",
        "|" + "---|" * len(names),
        *("| " + " | ".join("–" if v is None else str(v) for v in r) + " |" for r in rows),
        "",
    ])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(md)
    return MaterializeResult(metadata={"pairs": len(out["ref_token"]),
                                       "report": MetadataValue.md(md)})


def _draw(row: dict, points: np.ndarray, tile_width: int = 800) -> Image.Image:
    img = Image.open(_root() / row["cam_file"]).convert("RGB")
    p = _project(row, points)
    draw = ImageDraw.Draw(img)
    colors = (colormaps["turbo"](np.clip(p.depth / 50.0, 0, 1))[:, :3] * 255).astype(int)
    for (u, v), c in zip(p.uv, colors):
        draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=tuple(c))
    draw.text((12, 12), f"{row['channel']}  dt={row['dt_us'] / 1000:+.1f} ms", fill="white")
    scale = tile_width / img.width
    return img.resize((tile_width, round(img.height * scale)))


@asset(deps=[synced_frames], group_name="qa")
def projection_mosaics(context: AssetExecutionContext) -> MaterializeResult:
    """Per scene: the middle lidar keyframe on its 6 synced cameras, as one JPEG."""
    out_dir = Path(os.environ["DATA_OUT"]) / "qa" / "projection"
    out_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(duckdb_path()), read_only=True) as con:
        # middle keyframe of each scene, cameras matched to their own exposure
        mids = con.execute("""
            select ref_token from (
                select f.sample_data_token as ref_token,
                       row_number() over (partition by f.scene_token order by f.timestamp_us) as i,
                       count(*) over (partition by f.scene_token) as n
                from intermediate.int_sensor_frames f
                where f.channel = 'LIDAR_TOP' and f.is_key_frame
            ) where i = n // 2
        """).fetchall()
        tokens = ", ".join(f"'{t}'" for (t,) in mids)
        pairs = _pairs(con, f"s.within_tolerance and s.ref_token in ({tokens})")

    paths = []
    for ref in sorted({p["ref_token"] for p in pairs}):
        rows = {p["channel"]: p for p in pairs if p["ref_token"] == ref}
        any_row = next(iter(rows.values()))
        pts = load_lidar(_root() / any_row["lidar_file"])[:, :3].astype(np.float64)
        tiles = [[_draw(rows[ch], pts) for ch in line if ch in rows] for line in CAMERA_LAYOUT]
        w, h = tiles[0][0].size
        mosaic = Image.new("RGB", (3 * w, 2 * h))
        for r, line in enumerate(tiles):
            for c, tile in enumerate(line):
                mosaic.paste(tile, (c * w, r * h))
        path = out_dir / f"{any_row['scene_name']}.jpg"
        mosaic.save(path, quality=85)
        paths.append(str(path))

    return MaterializeResult(metadata={"images": len(paths), "dir": MetadataValue.path(str(out_dir)),
                                       "first": MetadataValue.path(paths[0])})
