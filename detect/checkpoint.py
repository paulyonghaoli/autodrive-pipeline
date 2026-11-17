"""Checkpoints a run can resume from mid-epoch, after any worker dies.

One file per checkpoint, written by rank 0 only (every rank holds the same weights and
optimizer state under DDP), with every rank's RNG state gathered into it. Written to a
temporary name and renamed, so a crash mid-write leaves the previous checkpoint intact; the
newest `keep` are kept.

Contents: model (unwrapped from DDP), optimizer, LR scheduler, grad scaler, the step, the
epoch and the step within it (the sampler resumes there, so no sample is repeated or
skipped), the sampler's layout (global batch, world size, seed: a resume must match), and
each rank's torch / CUDA / numpy / Python RNG state.
"""

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from detect.dist import Env


def rng_state() -> dict:
    s = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state()
    return s


def set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state(s["cuda"])


def path(run_dir: Path, step: int) -> Path:
    return run_dir / "checkpoints" / f"step-{step:08d}.pt"


def latest(run_dir: Path) -> Path | None:
    found = sorted((run_dir / "checkpoints").glob("step-*.pt"))
    return found[-1] if found else None


def save(run_dir: Path, state: dict, env: Env, keep: int = 2) -> dict:
    """Every rank calls this (to hand over its RNG state); rank 0 writes. Returns timings:
    seconds to gather, to serialize and write, and the file size."""
    t0 = time.perf_counter()
    rngs = [None] * env.world
    if env.distributed:
        dist.all_gather_object(rngs, rng_state())
    else:
        rngs = [rng_state()]
    t1 = time.perf_counter()
    info = {"ckpt_gather_s": t1 - t0}
    if env.main:
        p = path(run_dir, state["step"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        torch.save({**state, "rng": rngs, "world": env.world}, tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, p)
        for old in sorted(p.parent.glob("step-*.pt"))[:-keep]:
            old.unlink()
        info.update(ckpt_write_s=time.perf_counter() - t1, ckpt_mb=p.stat().st_size / 1e6)
    return info


def load(p: Path, env: Env) -> dict:
    state = torch.load(p, map_location="cpu", weights_only=False)
    rngs = state.pop("rng")
    if len(rngs) == env.world:  # same world size: each rank gets its own RNG state back
        set_rng_state(rngs[env.rank])
    return state
