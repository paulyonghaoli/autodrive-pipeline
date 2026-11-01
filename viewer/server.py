"""A local, read-only viewer for learning this repo: docs, data, keyframes, runs and search.

    make viewer                                    # http://localhost:8765
    uv run python -m viewer.server --port 8765 --env path/to/.env

It reads whatever dataset `.env` points at (mini or trainval): the DuckDB file (opened
read-only; close Dagster runs first, DuckDB has a single writer), the detection index, the
raw nuScenes files, the detector runs in $DATA_OUT/detect_runs that were trained on this
dataset's index, and M4's CLIP embeddings if they exist. Nothing is written.

Standard library HTTP server, JSON API under /api, the page in viewer/static. The page does
the drawing; the server does what needs the repo's code: loading multi-sweep lidar
(detect.data.load_points), matching predictions to ground truth (detect.gallery), and the
keyframe-ego -> pixel projection matrix of each camera (the M1 transform chain).
"""

import argparse
import functools
import io
import json
import os
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import duckdb
import numpy as np
import pyarrow.parquet as pq
from dotenv import load_dotenv

from autodrive.frames import inv_se3, se3
from detect.boxes import CLASS_RANGE, CLASSES
from detect.data import load_points
from detect.gallery import match_frame
from detect.index import index_path

REPO = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"
# Repo files the page may show: docs, code and results. Never .env, .git or the venv.
SHOWN_SUFFIXES = {".md", ".png", ".jpg", ".svg", ".py", ".sql", ".yml", ".yaml", ".toml",
                  ".sh", ".txt", ".json", ".jsonl"}
HIDDEN_PARTS = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"}
MAX_POINTS = 250_000
CAMERAS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
           "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]


def jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, float):
        return None if not np.isfinite(v) else v
    if isinstance(v, np.ndarray):
        return [jsonable(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if v is None or isinstance(v, (bool, int, str)):
        return v
    return str(v)


class Data:
    """Everything the handlers read, loaded once (the index) or lazily (runs, CLIP)."""

    def __init__(self):
        self.db = os.environ["DUCKDB_PATH"]
        self.root = Path(os.environ["NUSCENES_ROOT"])
        self.out = Path(os.environ["DATA_OUT"])
        self.con = duckdb.connect(self.db, read_only=True)
        self.index_file = index_path(self.db)
        rows = pq.read_table(self.index_file).to_pylist() if self.index_file.exists() else []
        self.rows = {r["sample_token"]: r for r in rows}
        self.by_scene: dict[str, list[str]] = {}
        for r in sorted(rows, key=lambda r: r["timestamp_us"]):
            self.by_scene.setdefault(r["scene_name"], []).append(r["sample_token"])
        splits = json.loads((REPO / "detect" / "splits.json").read_text())["splits"]
        self.split = {s: name for name in ("train", "val") for s in splits.get(name, [])}
        self.lock = threading.Lock()

    def cursor(self):
        return self.con.cursor()  # one per request: a DuckDB connection isn't thread-safe

    # --- runs -------------------------------------------------------------------------
    def runs(self) -> dict[str, dict]:
        out = {}
        for d in sorted((self.out / "detect_runs").glob("*/config.json")):
            cfg = json.loads(d.read_text())
            if Path(cfg.get("index", "")) != self.index_file:
                continue  # trained on the other dataset
            m = d.parent / "metrics.json"
            out[d.parent.name] = {"config": cfg,
                                  "metrics": json.loads(m.read_text()) if m.exists() else None,
                                  "has_predictions": (d.parent / "predictions.npz").exists()}
        return out

    @functools.lru_cache(maxsize=8)  # noqa: B019 (one Data per process)
    def predictions(self, run: str):
        return np.load(self.out / "detect_runs" / run / "predictions.npz")

    # --- CLIP -------------------------------------------------------------------------
    @functools.cached_property
    def clip(self):
        import lance
        path = self.out / "mining" / Path(self.db).stem / "clip.lance"
        if not path.exists():
            return None
        t = lance.dataset(str(path)).to_table()
        emb = np.stack(t.column("embedding").to_numpy(zero_copy_only=False)).astype(np.float32)
        return {"token": np.array(t.column("sample_token").to_pylist()),
                "camera": np.array(t.column("camera").to_pylist()), "emb": emb}


def keyframe(data: Data, token: str, run: str | None, score: float) -> dict:
    r = data.rows[token]
    cur = data.cursor()
    T_key = np.asarray(r["T_global_ego"], dtype=np.float64).reshape(4, 4)
    gt = np.asarray(r["boxes"], dtype=np.float64).reshape(-1, 9)
    gt_l = np.asarray(r["labels"], dtype=np.int64)
    pts = np.asarray(r["num_pts"])
    rng = np.array([CLASS_RANGE[c] for c in CLASSES])
    evaluated = (pts > 0) & (np.hypot(gt[:, 0], gt[:, 1]) < rng[gt_l])
    out = {"token": token, "scene": r["scene_name"], "timestamp_us": r["timestamp_us"],
           "split": data.split.get(r["scene_name"]), "classes": CLASSES,
           "sweeps": len(r["lidar_paths"]), "time_lag_s": r["time_lag_s"],
           "gt": [{"b": b, "c": c, "pts": p, "eval": e}
                  for b, c, p, e in zip(gt, gt_l, pts, evaluated)]}
    res = cur.execute("select * from mart.fct_keyframe_features where sample_token = ?", [token])
    row = res.fetchone()
    out["features"] = dict(zip([d[0] for d in res.description], row)) if row else {}
    scene = cur.execute("select description, location, is_night, is_rain from mart.dim_scene "
                        "where scene_name = ?", [r["scene_name"]]).fetchone()
    out["scene_info"] = dict(zip(["description", "location", "is_night", "is_rain"], scene or []))
    toks = data.by_scene[r["scene_name"]]
    i = toks.index(token)
    out["prev"], out["next"] = (toks[i - 1] if i else None), (toks[i + 1] if i + 1 < len(toks) else None)
    out["position"] = [i + 1, len(toks)]

    if run:
        pred = data.predictions(run)
        if f"{token}/boxes" in pred.files:
            pr = pred[f"{token}/boxes"].astype(np.float64)
            pr_l = pred[f"{token}/labels"].astype(np.int64)
            pr_s = pred[f"{token}/scores"].astype(np.float64)
            keep = (pr_s >= score) & (np.hypot(pr[:, 0], pr[:, 1]) < rng[pr_l])
            pr, pr_l, pr_s = pr[keep], pr_l[keep], pr_s[keep]
            ev = np.flatnonzero(evaluated)
            found, tp = match_frame(gt[ev], gt_l[ev], pr, pr_l, pr_s, score)
            for k, f in zip(ev, found):
                out["gt"][k]["found"] = bool(f)
            out["pred"] = [{"b": b, "c": c, "s": s, "tp": t} for b, c, s, t in zip(pr, pr_l, pr_s, tp)]
        else:
            out["pred_note"] = f"{run} has no predictions for this keyframe (it scores val scenes only)"

    # Cameras: P maps keyframe-ego coordinates to pixels through the camera's own ego pose
    # at its own timestamp (M1's ego-motion compensation), so the page can project anything.
    rows = cur.execute("""
        select f.channel, f.filename, f.width, f.height, f.timestamp_us, c.camera_intrinsic,
               c.tx, c.ty, c.tz, c.qw, c.qx, c.qy, c.qz,
               p.tx, p.ty, p.tz, p.qw, p.qx, p.qy, p.qz
        from intermediate.int_sensor_frames f
        join staging.stg_calibrated_sensor c using (calibrated_sensor_token)
        join staging.stg_ego_pose p using (ego_pose_token)
        where f.sample_token = ? and f.is_key_frame and f.modality = 'camera'""", [token]).fetchall()
    offsets = dict(cur.execute("select channel, trigger_offset_us from sync.trigger_offsets").fetchall())
    cams = []
    for ch, file, w, h, ts, K, *pose in rows:
        T_ego_cam, T_global_ego = se3(pose[0:3], pose[3:7]), se3(pose[7:10], pose[10:14])
        T = inv_se3(T_ego_cam) @ inv_se3(T_global_ego) @ T_key
        P = np.asarray(K, dtype=np.float64) @ T[:3, :]
        cams.append({"channel": ch, "file": file, "w": w, "h": h, "P": P,
                     "dt_ms": (ts - r["timestamp_us"]) / 1000,
                     "trigger_offset_ms": offsets.get(ch, 0) / 1000 if ch in offsets else None,
                     "ego_moved_m": float(np.linalg.norm(T_global_ego[:2, 3] - T_key[:2, 3]))})
    out["cameras"] = sorted(cams, key=lambda c: CAMERAS.index(c["channel"]) if c["channel"] in CAMERAS else 9)
    return out


def points(data: Data, token: str, sweeps: int) -> bytes:
    """float32 rows of x y z intensity lag in the keyframe's ego frame, at most MAX_POINTS."""
    p = load_points(data.rows[token], data.root, sweeps)
    p = p[(np.abs(p[:, 0]) < 60) & (np.abs(p[:, 1]) < 60)]
    if len(p) > MAX_POINTS:
        p = p[np.random.default_rng(0).choice(len(p), MAX_POINTS, replace=False)]
    return np.ascontiguousarray(p, dtype=np.float32).tobytes()


@functools.lru_cache(maxsize=256)
def image(root: str, file: str, width: int) -> bytes:
    from PIL import Image
    path = (Path(root) / file).resolve()
    if not path.is_relative_to(Path(root).resolve()) or path.suffix.lower() != ".jpg":
        raise FileNotFoundError(file)
    im = Image.open(path)
    if width and width < im.width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=85)
    return buf.getvalue()


def tables(data: Data) -> list[dict]:
    cur = data.cursor()
    names = cur.execute("select table_schema, table_name, table_type from information_schema.tables "
                        "order by table_schema, table_name").fetchall()
    out = []
    for s, t, kind in names:
        try:
            n = cur.execute(f'select count(*) from "{s}"."{t}"').fetchone()[0]
        except duckdb.Error:
            n = None
        out.append({"schema": s, "name": t, "kind": kind, "rows": n})
    return out


def query(data: Data, sql: str, limit: int = 500, params: list | None = None) -> dict:
    cur = data.cursor()
    try:
        res = cur.execute(sql, params or [])
        cols = [d[0] for d in res.description] if res.description else []
        rows = res.fetchmany(limit + 1)
    except duckdb.Error as e:
        return {"error": str(e)}
    return {"columns": cols, "rows": jsonable(rows[:limit]), "truncated": len(rows) > limit}


def scenes(data: Data) -> list[dict]:
    rows = data.cursor().execute(
        "select scene_name, description, location, is_night, is_rain from mart.dim_scene "
        "order by scene_name").fetchall()
    out = []
    for name, desc, loc, night, rain in rows:
        toks = data.by_scene.get(name, [])
        out.append({"scene": name, "description": desc, "location": loc, "night": night,
                    "rain": rain, "split": data.split.get(name), "keyframes": len(toks),
                    "boxes": sum(len(data.rows[t]["labels"]) for t in toks), "first": toks[0] if toks else None})
    return out


def search(data: Data, text: str, k: int) -> dict:
    clip = data.clip
    if clip is None:
        return {"error": "no CLIP embeddings for this dataset: run `make mine`"}
    from mining.embed import text_embedding
    with data.lock:  # one model load, then cached
        q = text_embedding([text])[0]
    sims = clip["emb"] @ q
    best: dict[str, tuple[float, str]] = {}
    for i in np.argsort(-sims):
        t = clip["token"][i]
        if t not in best:
            best[t] = (float(sims[i]), clip["camera"][i])
        if len(best) >= k:
            break
    cur = data.cursor()
    out = []
    for t, (s, cam) in best.items():
        row = cur.execute("select f.filename, k.scene_name, k.is_night, k.is_rain, k.n_ped_20m "
                          "from intermediate.int_sensor_frames f join mart.fct_keyframe_features k "
                          "using (sample_token) where f.sample_token = ? and f.channel = ? "
                          "and f.is_key_frame", [t, cam]).fetchone()
        if row:
            out.append({"token": t, "score": s, "camera": cam, "file": row[0], "scene": row[1],
                        "night": row[2], "rain": row[3], "n_ped_20m": row[4], "in_index": t in data.rows})
    return {"results": out}


def run_log(data: Data, run: str) -> dict:
    path = data.out / "detect_runs" / run / "log.jsonl"
    recs = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return {k: [r.get(k) for r in recs] for k in ("step", "loss", "heatmap", "reg", "lr",
                                                  "samples_per_s", "data_wait_fraction")}


def repo_files() -> list[str]:
    docs = [REPO / "README.md", *sorted((REPO / "docs").rglob("*.md"))]
    return [str(p.relative_to(REPO)) for p in docs]


def repo_file(rel: str) -> Path:
    p = (REPO / rel).resolve()
    if (not p.is_relative_to(REPO) or not p.is_file() or p.name.startswith(".env")
            or HIDDEN_PARTS & set(p.relative_to(REPO).parts)
            or (p.suffix.lower() not in SHOWN_SUFFIXES and p.name != "Makefile")):
        raise FileNotFoundError(rel)
    return p


TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
         ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".json": "application/json"}


def make_handler(data: Data):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: one line per error only
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def send(self, body: bytes, ctype: str, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if ctype == "application/json" else "max-age=3600")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page navigated away mid-response

        def json(self, obj, status=HTTPStatus.OK):
            self.send(json.dumps(jsonable(obj)).encode(), "application/json", status)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                self.route(u.path, q)
            except (FileNotFoundError, KeyError) as e:
                self.json({"error": f"not found: {e}"}, HTTPStatus.NOT_FOUND)
            except Exception as e:  # noqa: BLE001 (a viewer: show the error, keep serving)
                self.json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self):
            if urlparse(self.path).path != "/api/sql":
                return self.json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self.json(query(data, body.get("sql", "")))

        def route(self, path: str, q: dict):
            if path in ("/", "/index.html"):
                return self.send((STATIC / "index.html").read_bytes(), "text/html")
            if path.startswith("/static/"):
                p = (STATIC / path.removeprefix("/static/")).resolve()
                if not p.is_relative_to(STATIC) or not p.is_file():
                    raise FileNotFoundError(path)
                return self.send(p.read_bytes(), TYPES.get(p.suffix, "application/octet-stream"))
            if path.startswith("/repo/"):
                p = repo_file(unquote(path.removeprefix("/repo/")))
                return self.send(p.read_bytes(), TYPES.get(p.suffix.lower(), "text/plain; charset=utf-8"))
            if path == "/img":
                return self.send(image(str(data.root), q["f"], int(q.get("w", 800))), "image/jpeg")
            api = {
                "/api/overview": lambda: {
                    "duckdb": data.db, "nuscenes_root": str(data.root), "index": str(data.index_file),
                    "keyframes": len(data.rows), "scenes": len(data.by_scene),
                    "runs": len(data.runs()), "clip": (data.out / "mining" / Path(data.db).stem
                                                       / "clip.lance").exists(),
                    "trigger_offsets": query(data, "select * from sync.trigger_offsets order by channel"),
                    "sync_report": query(data, "select * from sync.sync_report")},
                "/api/docs": lambda: {"files": repo_files()},
                "/api/tables": lambda: {"tables": tables(data)},
                "/api/table": lambda: query(data, "select * from {} limit 200".format(
                    ".".join(f'"{p}"' for p in re.sub(r"[^\w.]", "", q["name"]).split(".", 1))), 200),
                "/api/scenes": lambda: {"scenes": scenes(data)},
                "/api/scene": lambda: {"scene": q["name"], "keyframes": query(
                    data, "select sample_token, timestamp_us, n_ped_20m, n_vehicles_50m, n_cyclists_40m, "
                          "n_construction, round(ego_speed_mps, 1) as ego_speed_mps from "
                          "mart.fct_keyframe_features where scene_name = ? order by timestamp_us",
                    params=[q["name"]])},
                "/api/keyframe": lambda: keyframe(data, q["token"], q.get("run") or None,
                                                  float(q.get("score", 0.3))),
                "/api/runs": lambda: {"runs": data.runs()},
                "/api/runlog": lambda: run_log(data, re.sub(r"[^\w.-]", "", q["run"])),
                "/api/search": lambda: search(data, q["q"], int(q.get("k", 24))),
            }
            if path == "/api/points":
                return self.send(points(data, q["token"], int(q.get("sweeps", 10))),
                                 "application/octet-stream")
            if path in api:
                return self.json(api[path]())
            raise FileNotFoundError(path)

    return Handler


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="localhost only by default")
    ap.add_argument("--env", default=".env", help="the .env naming the dataset to show")
    args = ap.parse_args(argv)
    load_dotenv(args.env, override=True)
    data = Data()
    print(f"{len(data.rows)} keyframes, {len(data.by_scene)} scenes from {data.db}")
    print(f"open http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host, args.port), make_handler(data)).serve_forever()


if __name__ == "__main__":
    main()
