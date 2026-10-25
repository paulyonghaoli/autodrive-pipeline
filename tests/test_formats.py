"""Round trip: every format writer + reader returns exactly what went in.

Writes the first 20 samples of samples/latest into each format under tmp_path. Skips
unless the samples and nuScenes are present.
"""

import os
from pathlib import Path

import pytest
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader

load_dotenv()
LATEST = Path(os.environ.get("DATA_OUT", "/nonexistent")) / "samples" / "latest"
pytestmark = pytest.mark.skipif(not (LATEST / "manifest.json").exists() or
                                not os.environ.get("NUSCENES_ROOT"),
                                reason="needs `make samples`")
N = 20


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    from formats import write
    root = tmp_path_factory.mktemp("formats")
    for fmt in ["parquet", "wds", "lance"]:
        write.main([fmt, "--limit", str(N), "--out", str(root / fmt)])
    return root


@pytest.fixture(scope="module")
def expected():
    from formats.common import CAMERAS, cam_key, decode, iter_records, latest_version_dir
    return [decode(r["lidar"], [r[f"{cam_key(c)}_jpeg"] for c in CAMERAS])
            for r in iter_records(latest_version_dir(), limit=N)]


def same(a, b) -> bool:
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_parquet_map_random_access(written, expected):
    from formats.parquet_fmt import ParquetMap
    ds = ParquetMap(written / "parquet")
    assert len(ds) == N
    for i in [7, 0, 19, 3]:  # out of order on purpose
        assert same(ds[i], expected[i])


def test_parquet_stream_in_order(written, expected):
    from formats.parquet_fmt import ParquetStream
    got = list(ParquetStream(written / "parquet", shuffle=False))
    assert len(got) == N and all(same(g, e) for g, e in zip(got, expected))


def test_wds_in_order(written, expected):
    from formats.wds_fmt import dataset
    got = list(dataset(written / "wds", shuffle_shards=False))
    assert len(got) == N and all(same(g, e) for g, e in zip(got, expected))


def test_lance_take_and_batched_take(written, expected):
    from formats.lance_fmt import LanceMap
    ds = LanceMap(written / "lance")
    assert len(ds) == N
    assert same(ds[5], expected[5])
    batch = ds.__getitems__([2, 11, 4])
    assert all(same(g, expected[i]) for g, i in zip(batch, [2, 11, 4]))


def test_column_projection_reads_one_camera(written):
    from formats.lance_fmt import LanceMap
    from formats.parquet_fmt import ParquetMap
    for ds in [ParquetMap(written / "parquet", cameras=["CAM_FRONT"]),
               LanceMap(written / "lance", cameras=["CAM_FRONT"])]:
        _, images = ds[0]
        assert images.shape[0] == 1


@pytest.mark.parametrize("make", ["parquet_stream", "wds", "lance"])
def test_workers_see_every_sample_once(written, expected, make):
    # Iterable datasets must shard across workers or each worker repeats the whole stream
    from formats.common import collate
    from formats.lance_fmt import LanceMap
    from formats.parquet_fmt import ParquetStream
    from formats.wds_fmt import dataset
    ds = {"parquet_stream": lambda: ParquetStream(written / "parquet"),
          "wds": lambda: dataset(written / "wds"),
          "lance": lambda: LanceMap(written / "lance")}[make]()
    loader = DataLoader(ds, batch_size=4, num_workers=2, collate_fn=collate)
    sizes = sorted(len(p) for points, _ in loader for p in points)
    assert sizes == sorted(len(e[0]) for e in expected)
