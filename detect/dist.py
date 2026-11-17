"""Distributed training plumbing: process group from torchrun's environment, and the sampler.

One process per GPU, launched by torchrun (or plain `python -m detect.train` for one process,
which runs the same code with world size 1). The sampler shards every *global* batch across
ranks and gradient-accumulation micro-batches in one fixed layout, so

    world 2, batch 4, accumulate 1   ==   world 1, batch 4, accumulate 2

see exactly the same samples at each optimizer step (tests/test_ddp.py checks the gradients
match too). An epoch is one shuffled permutation of the dataset, cut into
len // global_batch steps; the remainder (fewer than one global batch) is dropped, a
different remainder each epoch. Every other sample is seen exactly once per epoch.
"""

import datetime
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Env:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @property
    def main(self) -> bool:
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        return self.world > 1


def init(backend: str | None = None, device: str = "auto") -> Env:
    """Join the process group torchrun set up (RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR...).
    Without torchrun's variables: one process, no process group. backend defaults to nccl
    on CUDA and gloo on CPU (how the tests run two ranks without a second GPU)."""
    use_cuda = torch.cuda.is_available() if device == "auto" else device == "cuda"
    if "RANK" not in os.environ:
        return Env(device=torch.device("cuda" if use_cuda else "cpu"))
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if use_cuda:
        torch.cuda.set_device(local_rank)
    backend = backend or ("nccl" if use_cuda else "gloo")
    dev = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    # A dead peer should fail the job in minutes, not hang it for NCCL's default 10 min,
    # so torchrun can restart everyone from the last checkpoint.
    timeout = datetime.timedelta(seconds=int(os.environ.get("AUTODRIVE_PG_TIMEOUT_S", "300")))
    dist.init_process_group(backend, store=_attempt_store(rank, world, timeout), rank=rank,
                            world_size=world, timeout=timeout, device_id=dev if use_cuda else None)
    return Env(rank, world, local_rank, dev)


def _attempt_store(rank: int, world: int, timeout: datetime.timedelta) -> dist.Store:
    """torchrun's store, with keys prefixed by the restart attempt. After a worker dies and
    torchrun restarts them all, the agent's store still holds the dead generation's
    connection keys; gloo on torch 2.14 read them and the restarted ranks tried to connect to
    ports nobody listened on any more (tests/test_ddp.py's restart test caught it)."""
    from torch.distributed.rendezvous import _create_c10d_store

    store = _create_c10d_store(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]),
                               rank, world, timeout)
    return dist.PrefixStore(f"attempt-{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}", store)


def shutdown(env: Env) -> None:
    if env.distributed and dist.is_initialized():
        dist.destroy_process_group()


def barrier(env: Env) -> None:
    if env.distributed:
        dist.barrier()


def all_reduce_sum(t: torch.Tensor, env: Env) -> torch.Tensor:
    if env.distributed:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def scaled_lr(base_lr: float, global_batch: int, rule: str, base_batch: int = 4) -> float:
    """The learning rate for a global batch, from the one tuned at base_batch (M5: 1e-3 at
    batch 4, one GPU). 'sqrt' (the default) is the square-root rule for Adam-type optimizers
    (Malladi et al. 2022, "On the SDEs and scaling rules for adaptive gradient algorithms");
    'linear' is Goyal et al. 2017's rule for SGD; 'none' keeps base_lr."""
    k = global_batch / base_batch
    if rule == "sqrt":
        return base_lr * k ** 0.5
    if rule == "linear":
        return base_lr * k
    if rule == "none":
        return base_lr
    raise ValueError(f"lr scaling rule {rule!r}: sqrt, linear or none")


class ShardedBatchSampler:
    """Yields this rank's micro-batches, as lists of (dataset index, epoch) pairs.

    Step s, micro-batch m, rank r takes permutation positions
        ((s * accumulate + m) * world + r) * batch  ...  + batch
    of the epoch's permutation (seeded by seed and epoch, the same on every rank). The epoch
    travels with each index because DataLoader workers are persistent: a dataset attribute
    set in the main process never reaches them (M5's runs drew the same augmentation every
    epoch for that reason).

    start_step skips the first steps of the epoch, for resuming mid-epoch; it applies to
    the next iteration only.
    """

    def __init__(self, n: int, batch: int, world: int = 1, rank: int = 0,
                 accumulate: int = 1, shuffle: bool = True, seed: int = 0):
        self.n, self.batch, self.world, self.rank = n, batch, world, rank
        self.accumulate, self.shuffle, self.seed = accumulate, shuffle, seed
        self.epoch, self.start_step = 0, 0
        if self.steps_per_epoch == 0:
            raise ValueError(f"{n} samples is less than one global batch ({self.global_batch})")

    @property
    def global_batch(self) -> int:
        return self.batch * self.world * self.accumulate

    @property
    def steps_per_epoch(self) -> int:
        return self.n // self.global_batch

    def set_epoch(self, epoch: int, start_step: int = 0) -> None:
        self.epoch, self.start_step = epoch, start_step

    def permutation(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.n)
        return np.random.default_rng((self.seed, epoch)).permutation(self.n)

    def step_indices(self, epoch: int, step: int) -> list[list[int]]:
        """This rank's micro-batches (dataset indices) at one step of an epoch."""
        perm = self.permutation(epoch)
        out = []
        for m in range(self.accumulate):
            lo = ((step * self.accumulate + m) * self.world + self.rank) * self.batch
            out.append(perm[lo:lo + self.batch].tolist())
        return out

    def __len__(self) -> int:
        """Micro-batches left in this iteration."""
        return (self.steps_per_epoch - self.start_step) * self.accumulate

    def __iter__(self):
        perm, epoch = self.permutation(self.epoch), self.epoch
        for step in range(self.start_step, self.steps_per_epoch):
            for m in range(self.accumulate):
                lo = ((step * self.accumulate + m) * self.world + self.rank) * self.batch
                yield [(int(i), epoch) for i in perm[lo:lo + self.batch]]
        self.start_step = 0
