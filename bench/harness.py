"""Run one data-loading configuration and measure where the GPU would starve.

    uv run python -m bench.harness '{"reader": "wds", "num_workers": 4, "step_ms": 50}'

The training loop is faked but honest about overlap: each step pulls a batch (the main
thread blocks in next() if the loader isn't ready), copies it to the GPU, then keeps the
GPU busy for exactly `step_ms` with torch.cuda._sleep and synchronizes, like a real step
ending in loss.item(). DataLoader workers keep prefetching while the GPU "computes", so
data_wait_fraction is the share of wall time the GPU sat idle waiting for input.

Run each config in a fresh process (bench.run does): no leftover workers, page cache or
allocator state from the previous config. Prints one JSON result line.
"""

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import psutil
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from bench.suites import DEFAULT_VARIANT
from formats.common import (
    CAMERAS,
    collate,
    collate_encoded,
    decode,
    decode_turbo,
    encoded,
    fetch_only,
    latest_version_dir,
    s3_settings,
)

IMAGE_BYTES = 900 * 1600 * 3  # one decoded nuScenes camera frame, uint8
POINTS_BYTES = 35_000 * 5 * 4  # ~one sweep, float32


@dataclass
class RunConfig:
    reader: str  # parquet_map | parquet_stream | wds | lance
    cameras: int = 6  # 6 = all, 1 = CAM_FRONT only (column projection where possible)
    num_workers: int = 4
    prefetch_factor: int = 2
    batch_size: int = 8
    step_ms: float = 50.0  # simulated GPU time per step (model="sim" only)
    # sim = the calibrated GPU spin; bev_r18 / bev_r50 = a real training step on the decoded
    # images (RealStep: the camera encoder of a BEVDet-style model). M2b.
    model: str = "sim"
    n_batches: int = 100  # measured, after warmup
    warmup_batches: int = 5  # excluded from steady-state stats (but first_batch_s is kept)
    shuffle: bool = True
    shuffle_buffer: int = 256  # wds only
    decode: bool = True  # False = fetch only, no JPEG decode (fetch vs prep stalls)
    # pil = PIL in the workers (the original); turbo = torchvision's libjpeg-turbo in the
    # workers; nvjpeg = workers ship encoded JPEGs, the main process decodes on the GPU
    decoder: str = "pil"
    # nvjpeg only: decode batch n+1 in a thread, on its own CUDA stream, while step n runs
    # (decode_jpeg blocks its caller, so a stream alone doesn't overlap). gpu_decode_fraction
    # is then only the exposed part: the time the main loop waits for the decode to finish.
    overlap_decode: bool = False
    pin_memory: bool = True
    to_device: bool = True
    mp_context: str = "auto"  # fork | forkserver | spawn; auto = forkserver for lance
    cache: str = "warm"  # warm | cold: label only, bench.run drops caches for cold
    storage: str = "local"  # local | s3 (the local SeaweedFS store; `make s3-up`, then
    # `python -m formats.upload <variant>...`)
    variant: str | None = None  # formats/<version>/<variant>; default per reader
    seed: int = 0


def batch_bytes(cfg: RunConfig) -> int:
    images = cfg.cameras * (152_000 if cfg.decoder == "nvjpeg" else IMAGE_BYTES)
    per_sample = POINTS_BYTES + (images if cfg.decode else 64)
    return cfg.batch_size * per_sample


def format_root(cfg: RunConfig) -> Path:
    return (Path(os.environ["DATA_OUT"]) / "formats" / latest_version_dir().name
            / (cfg.variant or DEFAULT_VARIANT[cfg.reader]))


def build_loader(cfg: RunConfig) -> DataLoader:
    from formats.lance_fmt import LanceMap
    from formats.parquet_fmt import ParquetMap, ParquetStream
    from formats.wds_fmt import dataset as wds_dataset

    root = format_root(cfg)
    if not (root / "format_manifest.json").exists():
        raise FileNotFoundError(f"{root}: run `python -m formats.write ...` first")
    if cfg.storage == "s3":  # same bytes, uploaded by formats.upload; the manifest stays local
        root = f"s3://{s3_settings()['bucket']}/{root.parent.name}/{root.name}"
    cams = CAMERAS[:cfg.cameras]
    fn = {"pil": decode, "turbo": decode_turbo, "nvjpeg": encoded}[cfg.decoder] if cfg.decode else fetch_only
    map_style = cfg.reader in ("parquet_map", "lance")
    ds = {
        "parquet_map": lambda: ParquetMap(root, cams, decode_fn=fn),
        "lance": lambda: LanceMap(root, cams, decode_fn=fn),
        "parquet_stream": lambda: ParquetStream(root, cams, shuffle=cfg.shuffle, seed=cfg.seed,
                                                decode_fn=fn),
        "wds": lambda: wds_dataset(root, cams, shuffle_buffer=cfg.shuffle_buffer if cfg.shuffle else 0,
                                   shuffle_shards=cfg.shuffle, seed=cfg.seed, decode_fn=fn),
    }[cfg.reader]()
    kw = {}
    if cfg.num_workers > 0:
        ctx = cfg.mp_context if cfg.mp_context != "auto" else (  # the AWS SDK isn't fork-safe
            "forkserver" if cfg.reader == "lance" or cfg.storage == "s3" else "fork")
        kw = {"prefetch_factor": cfg.prefetch_factor, "multiprocessing_context": ctx}
    return DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                      shuffle=cfg.shuffle if map_style else None,
                      collate_fn=collate_encoded if cfg.decode and cfg.decoder == "nvjpeg" else collate,
                      pin_memory=cfg.pin_memory and torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(cfg.seed) if map_style else None,
                      **kw)


class TreeSampler(threading.Thread):
    """Samples the process tree (main + DataLoader workers) every 0.25 s: peak PSS and CPU
    time. PSS, not RSS: shared pages (shm batches, CoW) are split between processes instead
    of being counted once per process.

    Disk reads are measured system-wide from /proc/diskstats instead (start/end delta):
    the WSL kernel has no per-process /proc/<pid>/io, and device reads are what we want
    anyway, since page-cache hits don't count. Caveat: other processes' reads count too,
    so keep the machine quiet during runs.

    The disk window starts at mark_steady(), after warm-up: a cold reset also evicts the
    Python/CUDA libraries, and re-reading them (~0.8 GB of format libraries and more when
    workers start) would otherwise count as data reads. Start-up reads are kept separately."""

    def __init__(self):
        super().__init__(daemon=True)
        self.root = psutil.Process()
        self.peak_pss, self.cpu = 0, {}
        self.disk_t0 = self.disk_start = psutil.disk_io_counters().read_bytes
        self.disk_read = self.startup_disk_read = 0
        self.steady_at = None  # perf_counter() at mark_steady
        self._halt = threading.Event()  # not _stop: Thread uses that name internally

    def mark_steady(self):
        now = psutil.disk_io_counters().read_bytes
        self.startup_disk_read, self.disk_start = now - self.disk_t0, now
        self.steady_at = time.perf_counter()

    def _tree(self):
        return [self.root, *self.root.children(recursive=True)]

    def sample(self):
        pss = 0
        for p in self._tree():
            try:
                with p.oneshot():
                    pss += p.memory_full_info().pss
                    t = p.cpu_times()
                    self.cpu[p.pid] = t.user + t.system
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.peak_pss = max(self.peak_pss, pss)
        self.disk_read = psutil.disk_io_counters().read_bytes - self.disk_start

    def run(self):
        while not self._halt.wait(0.25):
            self.sample()

    def stop(self):
        self._halt.set()
        self.join()
        self.sample()


class RealStep:
    """A real training step on the batch's decoded images: the camera encoder of a
    BEVDet-style model (ResNet-18 or -50 at BEVDet's 256 x 704 input, then a 1x1 neck), with
    forward, backward and an AdamW update in bf16. Labels don't matter for throughput, so
    the loss is a placeholder on the features. It shares the GPU with nvJPEG decode, which
    the simulated spin didn't (M2's main caveat).

    Accepts the layouts the decoders produce: (B, cams, H, W, 3) from PIL, (B, cams, 3, H, W)
    from turbo, (N, 3, H, W) from nvJPEG; resizes on the GPU."""

    INPUT = (256, 704)

    def __init__(self, device, depth: int = 50):
        import torchvision
        trunk = getattr(torchvision.models, f"resnet{depth}")(weights=None)
        width = 2048 if depth >= 50 else 512
        self.net = torch.nn.Sequential(*list(trunk.children())[:-2], torch.nn.Conv2d(width, 256, 1))
        self.net = self.net.to(device, memory_format=torch.channels_last)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-4)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1) * 255

    def __call__(self, images: torch.Tensor):
        if images.shape[-1] == 3:  # HWC (PIL path)
            images = images.movedim(-1, -3)
        x = images.reshape(-1, *images.shape[-3:]).float()
        x = torch.nn.functional.interpolate(x, size=self.INPUT, mode="bilinear", antialias=False)
        x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = self.net(x).float().pow(2).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        torch.cuda.synchronize()  # a step ends when the GPU is done, like loss.item()

    def time_alone(self, batch_images: int, h: int = 900, w: int = 1600, n: int = 10) -> float:
        """ms per step on a synthetic batch already on the GPU: the model's own ceiling."""
        x = torch.randint(0, 255, (batch_images, 3, h, w), dtype=torch.uint8, device=self.mean.device)
        for _ in range(3):
            self(x)
        t = time.perf_counter()
        for _ in range(n):
            self(x)
        return (time.perf_counter() - t) / n * 1000


class GpuStep:
    """Keeps the GPU busy for a fixed *wall-clock* time. CPU sleep if there's no GPU.

    torch.cuda._sleep spins for a number of GPU clock cycles, and a laptop GPU's clock
    moves with load and temperature, so one calibrated call drifts (a "50 ms" step was
    taking ~140 ms). Instead: spin in ~1 ms chunks until the wall clock says done. The GPU
    is busy the whole time; the extra syncs cost microseconds."""

    def __init__(self):
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda._sleep(1_000_000)  # wake the GPU up
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            torch.cuda._sleep(10_000_000)
            end.record()
            torch.cuda.synchronize()
            self.cycles_per_ms = 10_000_000 / start.elapsed_time(end)

    def __call__(self, ms: float):
        if ms <= 0:
            return
        if not self.cuda:
            time.sleep(ms / 1000)
            return
        deadline = time.perf_counter() + ms / 1000
        chunk = max(1, int(self.cycles_per_ms))  # ~1 ms at calibration-time clocks
        while time.perf_counter() < deadline:
            torch.cuda._sleep(chunk)
            torch.cuda.synchronize()


def environment() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    shm = psutil.disk_usage("/dev/shm").total if Path("/dev/shm").exists() else 0
    return {
        "vm_memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "shm_gb": round(shm / 2**30, 1),
        "cpus": psutil.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "dataset_version": latest_version_dir().name,
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
    }


def run(cfg: RunConfig) -> dict:
    load_dotenv()
    result = {"config": asdict(cfg), "env": environment()}
    manifest = format_root(cfg) / "format_manifest.json"
    stored_per_sample = None
    if manifest.exists():
        m = json.loads(manifest.read_text())
        fmt_bytes = m["bytes"]
        # only the columns actually requested: 1 camera reads ~half a sample's bytes
        share = (POINTS_BYTES + cfg.cameras * 152_000) / (POINTS_BYTES + 6 * 152_000)
        stored_per_sample = fmt_bytes / m["samples"] * share
        result["format_bytes"] = fmt_bytes
        # "warm" can only mean in-RAM if the files fit in the page cache with room to spare
        result["fits_in_page_cache"] = fmt_bytes < 0.6 * psutil.virtual_memory().total
    in_flight = max(cfg.num_workers, 1) * cfg.prefetch_factor * batch_bytes(cfg)
    result["in_flight_bytes"] = in_flight
    shm = psutil.disk_usage("/dev/shm").total
    if cfg.num_workers > 0 and in_flight > 0.8 * shm:
        # Worker batches travel through /dev/shm; overflowing it crashes with a bus error
        result["skipped"] = f"in-flight batches {in_flight / 2**30:.1f} GiB > 80% of /dev/shm"
        return result

    step = GpuStep()
    device = torch.device("cuda" if step.cuda else "cpu")
    real = None
    if cfg.model in ("bev_r18", "bev_r50"):
        if not (step.cuda and cfg.decode):
            raise ValueError(f"model={cfg.model} needs CUDA and decoded images")
        real = RealStep(device, depth=int(cfg.model[5:]))
        result["model_step_ms_alone"] = real.time_alone(cfg.batch_size * cfg.cameras)
    elif cfg.model != "sim":
        raise ValueError(f"unknown model {cfg.model!r}")
    sampler = TreeSampler()
    sampler.start()
    t_start = time.perf_counter()
    it = iter(build_loader(cfg))
    gpu_decode = cfg.decode and cfg.decoder == "nvjpeg"
    if gpu_decode and not step.cuda:
        raise RuntimeError("decoder=nvjpeg needs CUDA")
    if cfg.overlap_decode and not gpu_decode:
        raise ValueError("overlap_decode needs decoder=nvjpeg")
    if gpu_decode:
        from concurrent.futures import ThreadPoolExecutor

        from torchvision.io import decode_jpeg
        decode_stream = torch.cuda.Stream()

        def gpu_decode_batch(jpegs):
            with torch.cuda.stream(decode_stream):
                images = torch.stack(decode_jpeg(jpegs, device=device))
            decode_stream.synchronize()
            return images
        pool, pending = ThreadPoolExecutor(1), None
    waits, h2ds, decs, steps = [], [], [], []
    first_batch_s = None
    for i in range(cfg.warmup_batches + cfg.n_batches):
        t0 = time.perf_counter()
        try:
            points, images = next(it)
        except StopIteration:
            break
        t1 = time.perf_counter()
        if first_batch_s is None:
            first_batch_s = t1 - t_start  # includes worker start-up and file opening
        on_gpu = None  # the decoded images the step trains on
        if cfg.to_device and step.cuda:
            if not gpu_decode:
                on_gpu = images.to(device, non_blocking=True)
            for p in points:
                p.to(device, non_blocking=True)
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if gpu_decode:  # GPU time the model doesn't get: counted apart from wait and step
            if cfg.overlap_decode:  # step this batch's predecessor; decode this one meanwhile
                on_gpu = pending.result() if pending is not None else None
                pending = pool.submit(gpu_decode_batch, images)
            else:
                on_gpu = gpu_decode_batch(images)
        t2d = time.perf_counter()
        if real is None:
            step(cfg.step_ms)
        elif on_gpu is not None:  # overlap mode has nothing to train on at the first batch
            real(on_gpu)
        t3 = time.perf_counter()
        if i == cfg.warmup_batches - 1:
            sampler.mark_steady()
        if i >= cfg.warmup_batches:
            waits.append(t1 - t0)
            h2ds.append(t2 - t1)
            decs.append(t2d - t2)
            steps.append(t3 - t2d)
    t_end = time.perf_counter()  # end of the disk window: worker shutdown isn't measured
    sampler.sample()
    disk_read = sampler.disk_read  # before shutdown: the sampler thread keeps updating it
    if gpu_decode:
        pool.shutdown()
    del it  # shut workers down before the final sample
    sampler.stop()
    if sampler.steady_at is None:  # no warm-up: the window is the whole run
        sampler.steady_at = t_start
    window_s = t_end - sampler.steady_at

    waits_a, total = np.array(waits), sum(waits) + sum(h2ds) + sum(decs) + sum(steps)
    n = len(waits)
    result.update({
        "batches": n,
        "samples_per_s": n * cfg.batch_size / total if total else None,
        "first_batch_s": first_batch_s,
        "data_wait_fraction": sum(waits) / total if total else None,
        "h2d_fraction": sum(h2ds) / total if total else None,
        "gpu_decode_fraction": sum(decs) / total if total else None,
        "gpu_busy_fraction": sum(steps) / total if total else None,
        "step_ms_actual": float(np.mean(steps) * 1000) if n else None,  # should ≈ step_ms
        "h2d_ms_mean": float(np.mean(h2ds) * 1000) if n else None,
        "wait_ms_p50": float(np.percentile(waits_a, 50) * 1000) if n else None,
        "wait_ms_p95": float(np.percentile(waits_a, 95) * 1000) if n else None,
        "wait_ms_p99": float(np.percentile(waits_a, 99) * 1000) if n else None,
        "peak_pss_gb": sampler.peak_pss / 2**30,
        "cpu_cores_used": sum(sampler.cpu.values()) / (time.perf_counter() - t_start),
        # measured batches only (see TreeSampler); start-up includes library re-reads
        "disk_read_gb": disk_read / 2**30,
        "startup_disk_read_gb": sampler.startup_disk_read / 2**30,
        # average over the window, not peak: a cold run averaging >1 GB/s on this laptop
        # was served by a cache (Windows' cache of the virtual disk), not the SSD
        "disk_mb_per_s": disk_read / 1e6 / window_s if window_s > 0 else None,
        # bytes read from disk per byte of samples delivered (stored size): ~1 is ideal,
        # >1 means the format reads data it throws away (e.g. whole Parquet row groups)
        "read_amplification": (disk_read / (n * cfg.batch_size * stored_per_sample)
                               if n and stored_per_sample else None),
        "wall_s": time.perf_counter() - t_start,
    })
    return result


if __name__ == "__main__":
    cfg = RunConfig(**json.loads(sys.argv[1]))
    print(json.dumps(run(cfg)))
