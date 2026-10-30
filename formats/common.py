"""The benchmark's logical sample, shared by every format.

One sample = one lidar sweep: points (N, 5) float32 in the ego frame, the 6 camera JPEGs
as encoded bytes (decoding is the loader's job and part of what's measured), each
camera's K and T_cam_ego, and a little metadata.

The flat columnar layout (one binary column per camera) is deliberate: Parquet and Lance
can then read "lidar + CAM_FRONT only" by column projection, while WebDataset, being
row-oriented tar members, still reads the whole sample. That difference is one of the
things the benchmark is meant to show.
"""

import os
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
LIDAR_COLUMNS = 5  # x, y, z, intensity, ring


def cam_key(channel: str) -> str:
    return channel.lower()  # cam_front, usable as a column name and a tar member suffix


SCHEMA = pa.schema(
    [("sample_id", pa.string()), ("scene_name", pa.string()), ("timestamp_us", pa.int64()),
     ("n_points", pa.int32()), ("lidar", pa.binary())]
    + [f for ch in CAMERAS for f in (
        (f"{cam_key(ch)}_jpeg", pa.binary()),
        (f"{cam_key(ch)}_K", pa.list_(pa.float64(), 9)),
        (f"{cam_key(ch)}_T", pa.list_(pa.float64(), 16)))]
)


def s3_settings() -> dict:
    """The local S3 store (SeaweedFS, docker-compose.yml). Test-only credentials."""
    return {"endpoint": os.environ.get("S3_ENDPOINT_URL", "http://localhost:8333"),
            "bucket": os.environ.get("S3_BUCKET", "autodrive"),
            "key": os.environ.get("S3_ACCESS_KEY", "autodrive"),
            "secret": os.environ.get("S3_SECRET_KEY", "autodrive-local-dev")}


_S3 = {}


def s3_fs():
    """pyarrow's native S3 filesystem, one per process: the AWS SDK isn't fork-safe, so
    S3 runs use forkserver workers (bench.harness) and each opens its own."""
    if _S3.get("pid") != os.getpid():
        from urllib.parse import urlparse

        from pyarrow import fs
        s, u = s3_settings(), urlparse(s3_settings()["endpoint"])
        _S3.update(pid=os.getpid(), fs=fs.S3FileSystem(
            endpoint_override=u.netloc, scheme=u.scheme, access_key=s["key"],
            secret_key=s["secret"], region="us-east-1"))
    return _S3["fs"]


def is_s3(root) -> bool:
    return str(root).startswith("s3://")


def list_files(root, pattern: str) -> list[str]:
    """Sorted paths under root matching a glob pattern, on local disk or s3://bucket/prefix."""
    if not is_s3(root):
        return sorted(str(p) for p in Path(root).glob(pattern))
    from fnmatch import fnmatch

    from pyarrow import fs
    infos = s3_fs().get_file_info(fs.FileSelector(str(root)[5:], recursive=False))
    return sorted(f"s3://{i.path}" for i in infos if fnmatch(i.base_name, pattern))


def open_file(path: str):
    """A seekable binary file for a local path or s3:// URL."""
    return s3_fs().open_input_file(path[5:]) if is_s3(path) else open(path, "rb")


def latest_version_dir() -> Path:
    return (Path(os.environ["DATA_OUT"]) / "samples" / "latest").resolve()


def iter_records(version_dir: Path, scenes: list[str] | None = None,
                 limit: int | None = None, replicas: int = 1) -> Iterator[dict]:
    """Yield flat records (SCHEMA) from a published samples version, in scene/time order.

    replicas > 1 repeats the data with suffixed ids ("<id>#r1") to make a bigger dataset;
    every copy is labelled, so nobody mistakes it for more real data.
    """
    nuscenes = Path(os.environ["NUSCENES_ROOT"])
    scene_dirs = sorted(p for p in (version_dir / "scenes").iterdir()
                        if scenes is None or p.name in scenes)
    n = 0
    for r in range(replicas):
        for scene_dir in scene_dirs:
            for row in pq.read_table(scene_dir / "samples.parquet").to_pylist():
                cams = {c["channel"]: c for c in row["cameras"]}
                if any(ch not in cams for ch in CAMERAS):
                    continue  # sweep at a scene edge with no frame for some camera
                rec = {
                    "sample_id": row["sample_id"] + (f"#r{r}" if r else ""),
                    "scene_name": row["scene_name"],
                    "timestamp_us": row["timestamp_us"],
                    "n_points": row["n_points"],
                    "lidar": np.load(scene_dir / row["lidar_path"]).tobytes(),
                }
                for ch in CAMERAS:
                    c, k = cams[ch], cam_key(ch)
                    rec[f"{k}_jpeg"] = (nuscenes / c["image_path"]).read_bytes()
                    rec[f"{k}_K"] = c["K"]
                    rec[f"{k}_T"] = c["T_cam_ego"]
                yield rec
                n += 1
                if limit is not None and n >= limit:
                    return


def record_batches(records: Iterator[dict], rows_per_batch: int) -> Iterator[pa.RecordBatch]:
    batch: list[dict] = []
    for rec in records:
        batch.append(rec)
        if len(batch) == rows_per_batch:
            yield pa.RecordBatch.from_pylist(batch, schema=SCHEMA)
            batch = []
    if batch:
        yield pa.RecordBatch.from_pylist(batch, schema=SCHEMA)


def decode(lidar: bytes, jpegs: list[bytes]) -> tuple[torch.Tensor, torch.Tensor]:
    """The loader-side work every format shares: bytes → tensors.
    Points (N, 5) float32; images (n_cams, H, W, 3) uint8."""
    images = torch.from_numpy(np.stack([
        np.array(Image.open(BytesIO(b)).convert("RGB")) for b in jpegs]))
    return _points(lidar), images


def _points(lidar: bytes) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(lidar, dtype=np.float32).reshape(-1, LIDAR_COLUMNS).copy())


def decode_turbo(lidar: bytes, jpegs: list[bytes]) -> tuple[torch.Tensor, torch.Tensor]:
    """`decode` with torchvision's libjpeg-turbo instead of PIL: no PIL image object, no
    RGB convert pass, no extra numpy copy. Images (n_cams, 3, H, W) uint8 (CHW, as a model
    takes them; `decode` is HWC)."""
    from torchvision.io import decode_jpeg
    return _points(lidar), torch.stack([
        decode_jpeg(torch.from_numpy(np.frombuffer(b, dtype=np.uint8).copy())) for b in jpegs])


def encoded(lidar: bytes, jpegs: list[bytes]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Points decoded, JPEGs left encoded (uint8 tensors) for nvJPEG on the GPU, which the
    harness runs in the main process. The workers' only work is the lidar copy."""
    return _points(lidar), [torch.from_numpy(np.frombuffer(b, dtype=np.uint8).copy()) for b in jpegs]


def collate_encoded(batch):
    """Like `collate`, but images stay a flat list of encoded JPEGs (batch × cameras)."""
    points, jpegs = zip(*batch)
    return list(points), [j for sample in jpegs for j in sample]


def fetch_only(lidar: bytes, jpegs: list[bytes]) -> tuple[torch.Tensor, torch.Tensor]:
    """Same I/O as `decode`, no CPU work: returns byte counts. Benchmarking a reader with
    this vs `decode` separates fetch stalls (I/O) from prep stalls (decode), as in
    Mohan et al., "Analyzing and Mitigating Data Stalls in DNN Training"."""
    return torch.tensor([len(lidar)]), torch.tensor([len(b) for b in jpegs])


def collate(batch):
    """Point clouds differ in size, so they stay a list; images stack."""
    points, images = zip(*batch)
    return list(points), torch.stack(images)

