"""Harness sanity: runs complete, fractions add up, and the /dev/shm guard refuses configs
that would crash. Uses the real written formats; skips without them."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()
FORMATS = Path(os.environ.get("DATA_OUT", "/nonexistent")) / "formats"
pytestmark = pytest.mark.skipif(not any(FORMATS.glob("*/wds/format_manifest.json")),
                                reason="needs `python -m formats.write ...`")


@pytest.mark.parametrize("reader", ["parquet_stream", "wds", "lance", "parquet_map"])
def test_run_completes_and_fractions_add_up(reader):
    from bench.harness import RunConfig, run
    # unshuffled: shuffled ParquetMap reads a whole row group per sample (minutes, not seconds)
    r = run(RunConfig(reader=reader, num_workers=0, n_batches=3, warmup_batches=1,
                      step_ms=5, cameras=1, shuffle=False))
    assert r["batches"] == 3
    parts = (r["data_wait_fraction"] + r["h2d_fraction"] + r["gpu_decode_fraction"]
             + r["gpu_busy_fraction"])
    assert parts == pytest.approx(1.0, abs=1e-6)
    assert r["samples_per_s"] > 0 and r["env"]["dataset_version"]
    # the simulated step must take wall-clock step_ms, whatever the GPU clock does
    assert r["step_ms_actual"] == pytest.approx(5, abs=1.5)
    # disk reads are split: start-up (libraries, file opens) vs the measured batches
    assert r["startup_disk_read_gb"] >= 0 and r["disk_read_gb"] >= 0


def test_fetch_only_returns_byte_counts():
    from bench.harness import RunConfig, build_loader
    points, images = next(iter(build_loader(RunConfig(reader="wds", num_workers=0,
                                                      decode=False, batch_size=2))))
    assert images.shape == (2, 6)  # 2 samples x 6 JPEG byte counts
    assert all(p.numel() == 1 for p in points)


def test_shm_guard_skips_oversized_prefetch():
    from bench.harness import RunConfig, run
    r = run(RunConfig(reader="wds", num_workers=64, prefetch_factor=64))
    assert "skipped" in r and "/dev/shm" in r["skipped"]


@pytest.mark.parametrize("decoder", ["turbo", "nvjpeg"])
def test_other_decoders_run(decoder):
    import torch

    from bench.harness import RunConfig, run
    if decoder == "nvjpeg" and not torch.cuda.is_available():
        pytest.skip("nvjpeg needs CUDA")
    r = run(RunConfig(reader="wds", decoder=decoder, num_workers=0, n_batches=2,
                      warmup_batches=1, step_ms=5, cameras=1, shuffle=False))
    assert r["batches"] == 2
    # only GPU decoding spends time between H2D and the step
    assert (r["gpu_decode_fraction"] > 0.01) == (decoder == "nvjpeg")


def test_overlapped_gpu_decode_hides_most_of_it():
    import torch

    from bench.harness import RunConfig, run
    if not torch.cuda.is_available():
        pytest.skip("nvjpeg needs CUDA")
    kw = {"reader": "wds", "decoder": "nvjpeg", "num_workers": 2, "n_batches": 6,
          "warmup_batches": 2, "step_ms": 60, "shuffle": False}
    serial, overlap = run(RunConfig(**kw)), run(RunConfig(**kw, overlap_decode=True))
    assert overlap["batches"] == serial["batches"] == 6
    assert overlap["gpu_decode_fraction"] < serial["gpu_decode_fraction"] / 2


@pytest.mark.parametrize("reader", ["parquet_stream", "wds", "lance"])
def test_s3_storage_reads_the_same_samples(reader):
    from bench.harness import RunConfig, build_loader
    from formats.common import list_files, s3_settings
    try:
        root = f"s3://{s3_settings()['bucket']}/{next(FORMATS.iterdir()).name}/wds"
        uploaded = bool(list_files(root, "shard-*.tar"))
    except OSError:
        uploaded = False
    if not uploaded:
        pytest.skip("local S3 not running or formats not uploaded (formats.upload)")
    kw = {"reader": reader, "num_workers": 0, "batch_size": 2, "cameras": 1, "shuffle": False}
    local = next(iter(build_loader(RunConfig(**kw))))
    s3 = next(iter(build_loader(RunConfig(**kw, storage="s3"))))
    assert all((a == b).all() for a, b in zip(local[0], s3[0]))
    assert (local[1] == s3[1]).all()


@pytest.mark.parametrize("decoder,overlap", [("pil", False), ("turbo", False), ("nvjpeg", True)])
def test_real_model_step_trains_on_every_decoder_layout(decoder, overlap):
    import torch

    from bench.harness import RunConfig, run
    if not torch.cuda.is_available():
        pytest.skip("the real step needs CUDA")
    r = run(RunConfig(reader="wds", decoder=decoder, overlap_decode=overlap, model="bev_r50",
                      num_workers=2, n_batches=3, warmup_batches=1, batch_size=2, shuffle=False))
    assert r["batches"] == 3 and r["model_step_ms_alone"] > 0
    assert r["gpu_busy_fraction"] > 0
