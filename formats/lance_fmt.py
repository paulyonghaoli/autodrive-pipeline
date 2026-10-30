"""Lance: columnar like Parquet, but designed for fast random access to individual rows.

Read: map-style, so the DataLoader's sampler gives true global shuffle. `__getitems__` lets
the DataLoader fetch a whole batch with one `take()` call instead of one call per sample.
That's the kind of API difference the benchmark should make visible.

Fork safety: lance runs a multithreaded runtime once it's used, and warns that it isn't
fork-safe. Opening the dataset per process (below) avoids sharing a handle, but the parent
has already touched lance (count_rows), so forked DataLoader workers can still inherit a
runtime mid-flight. Use DataLoader(multiprocessing_context="forkserver") for Lance. That
makes worker start-up slower than fork, which the benchmark records.
"""

import os
import time
from pathlib import Path

import lance
import pyarrow as pa
from torch.utils.data import Dataset

from formats.common import CAMERAS, SCHEMA, cam_key, decode, is_s3, record_batches, s3_settings


def open_dataset(root) -> lance.LanceDataset:
    if not is_s3(root):
        return lance.dataset(str(root))
    s = s3_settings()
    return lance.dataset(str(root), storage_options={
        "endpoint": s["endpoint"], "access_key_id": s["key"], "secret_access_key": s["secret"],
        "region": "us-east-1", "allow_http": "true"})


def write(records, out_dir: Path, rows_per_file: int = 512, rows_per_group: int = 64) -> dict:
    t0 = time.perf_counter()
    counted = {"n": 0}

    def batches():
        for b in record_batches(records, rows_per_group):
            counted["n"] += b.num_rows
            yield b

    lance.write_dataset(pa.RecordBatchReader.from_batches(SCHEMA, batches()), str(out_dir),
                        mode="create", max_rows_per_file=rows_per_file,
                        max_rows_per_group=rows_per_group)
    files = len(list((out_dir / "data").glob("*.lance")))
    return {"samples": counted["n"], "files": files, "seconds": time.perf_counter() - t0}


class LanceMap(Dataset):
    def __init__(self, root: Path, cameras: list[str] = CAMERAS, decode_fn=decode):
        self.root, self.cameras, self.decode_fn = root, cameras, decode_fn
        self.columns = ["lidar"] + [f"{cam_key(c)}_jpeg" for c in cameras]
        self.n = open_dataset(root).count_rows()
        self._pid, self._ds = None, None

    def _dataset(self):
        if self._pid != os.getpid():  # open per process; don't share handles across fork
            self._pid, self._ds = os.getpid(), open_dataset(self.root)
        return self._ds

    def __len__(self):
        return self.n

    def _decode(self, row: dict):
        return self.decode_fn(row["lidar"], [row[f"{cam_key(c)}_jpeg"] for c in self.cameras])

    def __getitem__(self, i):
        return self._decode(self._dataset().take([i], columns=self.columns).to_pylist()[0])

    def __getitems__(self, indices: list[int]):
        rows = self._dataset().take(indices, columns=self.columns).to_pylist()
        return [self._decode(r) for r in rows]
