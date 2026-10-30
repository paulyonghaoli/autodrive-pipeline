"""Parquet: the warehouse default. What you'd get if you "just used the lake".

Write: row groups of ~row_group_mb, files rotated at ~file_mb. JPEG bytes don't compress,
so compression mostly affects the lidar column.

Read, two ways, because Parquet's unit of I/O is the row group, not the row:
- ParquetMap: true random access (global shuffle). Each sample decodes a whole row group
  (or at least its column chunks), so shuffled access pays for ~row_group_rows samples to
  get one. A one-group cache only helps sequential access.
- ParquetStream: iterate row groups in shuffled order and shuffle rows within each. Cheap
  I/O, but shuffle quality is bounded by the row-group size (like a WebDataset buffer).
"""

import os
import random
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from formats.common import CAMERAS, SCHEMA, cam_key, decode, list_files, open_file, record_batches


def write(records, out_dir: Path, compression: str = "zstd", row_group_mb: int = 128,
          file_mb: int = 1024, approx_sample_mb: float = 1.6) -> dict:
    rows_per_group = max(1, round(row_group_mb / approx_sample_mb))
    groups_per_file = max(1, round(file_mb / row_group_mb))
    out_dir.mkdir(parents=True)
    t0, n, files, writer, groups = time.perf_counter(), 0, 0, None, 0
    for batch in record_batches(records, rows_per_group):
        if writer is None or groups == groups_per_file:
            if writer:
                writer.close()
            writer = pq.ParquetWriter(out_dir / f"part-{files:05d}.parquet", SCHEMA,
                                      compression=None if compression == "none" else compression,
                                      use_dictionary=False)  # binary blobs: dictionaries don't help
            files, groups = files + 1, 0
        writer.write_batch(batch, row_group_size=batch.num_rows)
        n, groups = n + batch.num_rows, groups + 1
    if writer:
        writer.close()
    return {"samples": n, "files": files, "rows_per_group": rows_per_group,
            "seconds": time.perf_counter() - t0}


def _columns(cameras: list[str]) -> list[str]:
    return ["lidar"] + [f"{cam_key(c)}_jpeg" for c in cameras]


def _sample(row: dict, cameras: list[str], decode_fn=decode):
    return decode_fn(row["lidar"], [row[f"{cam_key(c)}_jpeg"] for c in cameras])


class _Files:
    """Lazily opened per process: file handles must not cross a fork."""

    def __init__(self, root: Path):
        self.paths = list_files(root, "*.parquet")
        metas = {p: pq.ParquetFile(open_file(p)).metadata for p in self.paths}
        self.groups = [(p, g, metas[p].row_group(g).num_rows)
                       for p in self.paths for g in range(metas[p].num_row_groups)]
        self._pid, self._open = None, {}

    def read_group(self, i: int, columns: list[str]) -> pa.Table:
        if self._pid != os.getpid():
            self._pid, self._open = os.getpid(), {}
        path, g, _ = self.groups[i]
        if path not in self._open:
            self._open[path] = pq.ParquetFile(open_file(path))
        f = self._open[path]
        return f.read_row_group(g, columns=columns)


class ParquetMap(Dataset):
    def __init__(self, root: Path, cameras: list[str] = CAMERAS, decode_fn=decode):
        self.files, self.cameras, self.decode_fn = _Files(root), cameras, decode_fn
        self.index = [(gi, r) for gi, (_, _, n) in enumerate(self.files.groups) for r in range(n)]
        self._cached = (None, None)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        gi, r = self.index[i]
        if self._cached[0] != gi:
            self._cached = (gi, self.files.read_group(gi, _columns(self.cameras)))
        return _sample(self._cached[1].slice(r, 1).to_pylist()[0], self.cameras, self.decode_fn)


class ParquetStream(IterableDataset):
    def __init__(self, root: Path, cameras: list[str] = CAMERAS, shuffle: bool = True,
                 seed: int = 0, decode_fn=decode):
        self.files, self.cameras, self.shuffle, self.seed = _Files(root), cameras, shuffle, seed
        self.decode_fn = decode_fn

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        order = list(range(len(self.files.groups)))
        rng = random.Random(self.seed)
        if self.shuffle:
            rng.shuffle(order)
        for gi in order[wid::nw]:  # shard row groups across workers: no duplicates
            rows = self.files.read_group(gi, _columns(self.cameras)).to_pylist()
            if self.shuffle:
                rng.shuffle(rows)
            for row in rows:
                yield _sample(row, self.cameras, self.decode_fn)
