"""Where a training step's time goes, per rank: data wait, host-to-device copy, forward,
backward, optimizer, and the step's two collectives.

Data wait is host time blocked on the DataLoader. Everything else is timed with CUDA events
on the compute stream (perf_counter on CPU), so a phase's time is when the GPU finished it,
not when Python queued it, and timing doesn't add a synchronization per step: the events are
read once per log window.

Gradient all-reduce under DDP overlaps the backward pass (bucket by bucket, on NCCL's own
stream), so it has no clean boundary on the compute stream. What it costs is the *exposed*
part: backward with the all-reduce minus backward without it. `detect.train --no-sync-steps N`
runs the last N steps of a benchmark run under DDP's no_sync() to measure exactly that, and
comm_bench() times an all-reduce of the gradients' size alone (its unoverlapped cost and the
link's bus bandwidth).
"""

import threading
import time
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist

PHASES = ("data_wait", "h2d", "norm_sync", "forward", "backward", "optimizer")


class StepTimer:
    def __init__(self, device: torch.device, nvtx: bool = False):
        self.cuda = device.type == "cuda"
        self.nvtx = nvtx and self.cuda
        self.pending: list[tuple[list[tuple[str, object, object]], dict[str, float]]] = []
        self._marks: list[tuple[str, object, object]] = []
        self._host: dict[str, float] = defaultdict(float)
        self._open: tuple[str, object] | None = None

    def _now(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def start_step(self) -> None:
        self._marks, self._host = [], defaultdict(float)

    def host(self, phase: str, seconds: float) -> None:
        """Time measured on the host (data wait)."""
        self._host[phase] += seconds

    def begin(self, phase: str) -> None:
        if self.nvtx:
            torch.cuda.nvtx.range_push(phase)
        self._open = (phase, self._now())

    def end(self) -> None:
        phase, start = self._open
        self._marks.append((phase, start, self._now()))
        self._open = None
        if self.nvtx:
            torch.cuda.nvtx.range_pop()

    def end_step(self) -> None:
        self.pending.append((self._marks, dict(self._host)))

    def collect(self) -> list[dict]:
        """Per-step phase seconds for every step since the last collect (synchronizes)."""
        if self.cuda:
            torch.cuda.synchronize()
        out = []
        for marks, host in self.pending:
            rec = defaultdict(float, host)
            for phase, a, b in marks:
                rec[phase] += a.elapsed_time(b) / 1e3 if self.cuda else b - a
            out.append(dict(rec))
        self.pending = []
        return out


def summarize(steps: list[dict], wall: float) -> dict:
    """Mean seconds per step for each phase, and each phase's share of wall time."""
    n = max(len(steps), 1)
    mean = {p: float(np.sum([s.get(p, 0.0) for s in steps]) / n) for p in PHASES}
    per_step = wall / n
    return {"step_s": per_step, **{f"{p}_s": v for p, v in mean.items()},
            **{f"{p}_frac": v / per_step for p, v in mean.items()}}


class GpuMonitor:
    """Samples GPU utilization (NVML, via torch.cuda.utilization) every `period` seconds in
    a thread; window() returns the mean since the last call."""

    def __init__(self, device: torch.device, period: float = 0.1):
        self.device, self.period = device, period
        self.samples: list[float] = []
        self._stop = threading.Event()
        self.ok = device.type == "cuda"
        if self.ok:
            try:
                torch.cuda.utilization(device)
            except Exception:  # noqa: BLE001 (no NVML, e.g. some containers): memory only
                self.ok = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        if self.ok:
            self._thread.start()

    def _run(self):
        while not self._stop.wait(self.period):
            self.samples.append(torch.cuda.utilization(self.device))

    def window(self) -> dict:
        out = {}
        if self.ok and self.samples:
            s, self.samples = self.samples, []
            out["gpu_util_pct"] = float(np.mean(s))
        if self.device.type == "cuda":
            out["max_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 1e9
            out["max_reserved_gb"] = torch.cuda.max_memory_reserved(self.device) / 1e9
        return out

    def stop(self):
        self._stop.set()


def comm_bench(numel: int, device: torch.device, iters: int = 20, warmup: int = 5) -> dict:
    """All-reduce a float32 buffer of `numel` elements (the gradients' size) across every
    rank, alone: median seconds, algorithm bandwidth (bytes / time) and bus bandwidth
    (algbw * 2(n-1)/n, NCCL-tests' convention, comparable to the link's rated speed)."""
    if not (dist.is_available() and dist.is_initialized()):
        return {}
    n = dist.get_world_size()
    buf = torch.ones(numel, dtype=torch.float32, device=device)
    times = []
    for i in range(warmup + iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        dist.barrier()
        t = time.perf_counter()
        dist.all_reduce(buf)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t)
    sec = float(np.median(times))
    nbytes = numel * 4
    algbw = nbytes / sec
    return {"allreduce_bytes": nbytes, "allreduce_s": sec, "allreduce_p90_s": float(np.percentile(times, 90)),
            "algbw_GBps": algbw / 1e9, "busbw_GBps": algbw * 2 * (n - 1) / n / 1e9}
