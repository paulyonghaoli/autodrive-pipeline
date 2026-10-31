"""The detection index: one row per keyframe with everything training needs except the points.

    uv run python -m detect.index        # from $DUCKDB_PATH into $DATA_OUT/detection/<db>/

Per keyframe: the LIDAR_TOP file of the keyframe and of up to 9 earlier sweeps, each with
T_key_ego<-lidar (that sweep's sensor -> its ego pose -> global -> the keyframe's ego pose:
M1's ego-motion compensation chain) and its time lag; and the annotated boxes moved into the
keyframe's ego frame. Points stay in the source .pcd.bin files (immutable, already on disk)
and are read and transformed by detect.data at load time; whether to materialize them as
well is M3's measured decision (docs/PLAN.md).

Built from the DuckDB models (int_sensor_frames, int_keyframe_boxes), so the same code
indexes nuScenes-mini and trainval.
"""

import argparse
import os
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv

from autodrive.frames import inv_se3, quat_to_rot, se3
from detect.boxes import CLASSES

N_SWEEPS = 10  # the keyframe + 9 earlier sweeps = 0.45 s of lidar at 20 Hz

LIDAR_SQL = """
select f.scene_name, f.sample_data_token, f.sample_token, f.is_key_frame, f.timestamp_us, f.filename,
       c.tx as c_tx, c.ty as c_ty, c.tz as c_tz, c.qw as c_qw, c.qx as c_qx, c.qy as c_qy, c.qz as c_qz,
       p.tx as p_tx, p.ty as p_ty, p.tz as p_tz, p.qw as p_qw, p.qx as p_qx, p.qy as p_qy, p.qz as p_qz
from intermediate.int_sensor_frames f
join staging.stg_calibrated_sensor c using (calibrated_sensor_token)
join staging.stg_ego_pose p using (ego_pose_token)
where f.channel = 'LIDAR_TOP'
order by f.scene_name, f.timestamp_us
"""

BOX_SQL = """
select sample_token, detection_name, tx, ty, tz, width, length, height, qw, qx, qy, qz, vx, vy,
       num_lidar_pts, num_radar_pts
from intermediate.int_keyframe_boxes
where detection_name is not null
order by sample_token, sample_annotation_token
"""

SCHEMA = pa.schema([
    ("sample_token", pa.string()), ("scene_name", pa.string()), ("timestamp_us", pa.int64()),
    ("lidar_paths", pa.list_(pa.string())),            # keyframe first, then older sweeps
    ("T_key_lidar", pa.list_(pa.list_(pa.float64(), 16))),
    ("time_lag_s", pa.list_(pa.float32())),
    ("T_global_ego", pa.list_(pa.float64(), 16)),      # the keyframe's: to submit in global
    # Boxes in the keyframe's ego frame: x y z w l h yaw vx vy (velocity nan if unknown)
    ("boxes", pa.list_(pa.list_(pa.float32(), 9))),
    ("labels", pa.list_(pa.int8())),                   # index into detect.boxes.CLASSES
    ("num_pts", pa.list_(pa.int32())),                 # lidar + radar points in the box
])


def _pose(r: dict, k: str) -> np.ndarray:
    return se3([r[f"{k}_tx"], r[f"{k}_ty"], r[f"{k}_tz"]],
               [r[f"{k}_qw"], r[f"{k}_qx"], r[f"{k}_qy"], r[f"{k}_qz"]])


def ego_boxes(rows: dict, idx: np.ndarray, T_ego_global: np.ndarray) -> np.ndarray:
    """(M, 9) boxes from global into an ego frame: centre by the full transform, heading as
    the yaw of the composed rotation, velocity rotated (it's a direction, not a point)."""
    R = T_ego_global[:3, :3]
    out = np.zeros((len(idx), 9), dtype=np.float64)
    for n, i in enumerate(idx):
        c = np.array([rows["tx"][i], rows["ty"][i], rows["tz"][i]])
        Rb = R @ quat_to_rot([rows["qw"][i], rows["qx"][i], rows["qy"][i], rows["qz"][i]])
        v = R @ np.array([rows["vx"][i], rows["vy"][i], 0.0])
        out[n] = [*(R @ c + T_ego_global[:3, 3]), rows["width"][i], rows["length"][i],
                  rows["height"][i], np.arctan2(Rb[1, 0], Rb[0, 0]), v[0], v[1]]
    return out


def build(con) -> pa.Table:
    cur = con.execute(LIDAR_SQL)
    names = [d[0] for d in cur.description]
    lidar = [dict(zip(names, r)) for r in cur.fetchall()]
    b = con.execute(BOX_SQL).fetchnumpy()
    for k in ("vx", "vy"):
        b[k] = np.ma.filled(np.ma.asarray(b[k], dtype=float), np.nan)
    by_sample: dict[str, list[int]] = {}
    for i, t in enumerate(b["sample_token"]):
        by_sample.setdefault(t, []).append(i)
    cls = {c: n for n, c in enumerate(CLASSES)}

    rows, scene_start = [], 0
    for i, r in enumerate(lidar):
        if i > 0 and r["scene_name"] != lidar[i - 1]["scene_name"]:
            scene_start = i
        if not r["is_key_frame"]:
            continue
        T_global_ego = _pose(r, "p")
        T_ego_global = inv_se3(T_global_ego)
        sweeps = lidar[max(scene_start, i - N_SWEEPS + 1):i + 1][::-1]
        idx = np.asarray(by_sample.get(r["sample_token"], []), dtype=np.int64)
        rows.append({
            "sample_token": r["sample_token"], "scene_name": r["scene_name"],
            "timestamp_us": r["timestamp_us"],
            "lidar_paths": [s["filename"] for s in sweeps],
            "T_key_lidar": [(T_ego_global @ _pose(s, "p") @ _pose(s, "c")).ravel().tolist()
                            for s in sweeps],
            "time_lag_s": [1e-6 * (r["timestamp_us"] - s["timestamp_us"]) for s in sweeps],
            "T_global_ego": T_global_ego.ravel().tolist(),
            "boxes": ego_boxes(b, idx, T_ego_global).tolist(),
            "labels": [cls[b["detection_name"][j]] for j in idx],
            "num_pts": [int(b["num_lidar_pts"][j] + b["num_radar_pts"][j]) for j in idx],
        })
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def index_path(db_path: str | None = None) -> Path:
    db = Path(db_path or os.environ["DUCKDB_PATH"])
    return Path(os.environ["DATA_OUT"]) / "detection" / db.stem / "index.parquet"


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    args = ap.parse_args(argv)
    con = duckdb.connect(args.db, read_only=True)
    table = build(con)
    out = index_path(args.db)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")
    n_boxes = sum(len(x) for x in table.column("labels").to_pylist())
    print(f"{table.num_rows} keyframes, {n_boxes} boxes -> {out}")


if __name__ == "__main__":
    main()
