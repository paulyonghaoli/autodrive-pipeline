"""WebDataset: samples as consecutive members of large tar shards (Aizman et al.).

Write: one tar member per field (`<key>.lidar.f32`, `<key>.cam_front.jpg`, ...,
`<key>.meta.json`), shards rotated at ~shard_mb.

Read: shards stream sequentially, so I/O is large and contiguous, and it works the same
from local disk or object storage. The cost is shuffle quality: shards are shuffled, and
samples only within a buffer, never globally. Row-oriented, so asking for one camera still
reads all six off disk.
"""

import json
import sys
import time
from functools import partial
from pathlib import Path

import webdataset as wds

from formats.common import CAMERAS, cam_key, decode, list_files, s3_fs


def _gopen_s3(url, mode="rb", bufsize=8192):
    """Stream a shard with pyarrow's S3 client. Buffered: unbuffered, every small read the
    tar parser makes is its own ranged GET (7 samples/s, 37 s to the first batch)."""
    return s3_fs().open_input_stream(url[5:], buffer_size=16 << 20)


# Registered at import, so forkserver/spawn workers (which re-import this module) get it too
sys.modules["webdataset.gopen"].gopen_schemes["s3"] = _gopen_s3


def write(records, out_dir: Path, shard_mb: int = 512) -> dict:
    out_dir.mkdir(parents=True)
    t0, n = time.perf_counter(), 0
    with wds.ShardWriter(str(out_dir / "shard-%06d.tar"), maxsize=shard_mb * 1_000_000,
                         verbose=0) as sink:
        for rec in records:
            sample = {
                "__key__": rec["sample_id"],
                "lidar.f32": rec["lidar"],
                "meta.json": json.dumps({
                    "scene_name": rec["scene_name"], "timestamp_us": rec["timestamp_us"],
                    "n_points": rec["n_points"],
                    **{f"{cam_key(c)}_{m}": rec[f"{cam_key(c)}_{m}"]
                       for c in CAMERAS for m in ("K", "T")},
                }).encode(),
            }
            for c in CAMERAS:
                sample[f"{cam_key(c)}.jpg"] = rec[f"{cam_key(c)}_jpeg"]
            sink.write(sample)
            n += 1
        files = sink.shard
    return {"samples": n, "files": files, "seconds": time.perf_counter() - t0}


def dataset(root: Path, cameras: list[str] = CAMERAS, shuffle_buffer: int = 0,
            shuffle_shards: bool = True, seed: int = 0, decode_fn=decode) -> wds.WebDataset:
    """IterableDataset of (points, images). Shards are split across DataLoader workers, so
    there are no duplicates; use more shards than workers or some workers sit idle."""
    urls = list_files(root, "shard-*.tar")
    ds = wds.WebDataset(urls, shardshuffle=len(urls) if shuffle_shards else False,
                        workersplitter=wds.split_by_worker, nodesplitter=wds.single_node_only,
                        seed=seed, empty_check=False)
    if shuffle_buffer:
        ds = ds.shuffle(shuffle_buffer, seed=seed)
    # partial of a module-level function, not a lambda: spawn/forkserver workers pickle it
    return ds.map(partial(_to_sample, cameras=cameras, decode_fn=decode_fn))


def _to_sample(s: dict, cameras: list[str], decode_fn):
    return decode_fn(s["lidar.f32"], [s[f"{cam_key(c)}.jpg"] for c in cameras])
