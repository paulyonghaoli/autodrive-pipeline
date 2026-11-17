"""Multi-GPU training without a second GPU: two ranks on CPU over gloo, on the synthetic
fixture (detect.data.SyntheticDetection, a 128 x 128 grid), through the real CLI.

What has to hold for N-GPU runs to be the same experiment as one-GPU runs:
- the sampler gives every sample once per epoch, sharded the same way at any world size;
- one step on 2 ranks computes the same loss and gradients as one process accumulating the
  same 2 micro-batches;
- a run killed partway and resumed (mid-epoch, by torchrun's restart too) ends with the same
  weights as one that wasn't, having trained on every sample exactly once per epoch.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from detect.data import SyntheticDetection, collate
from detect.dist import ShardedBatchSampler, scaled_lr
from detect.loss import normalizers, total_loss
from detect.model import PillarDetector

CPU = ["--fixture-extent", "12.8", "--device", "cpu", "--precision", "fp32", "--workers", "1",
       "--log-every", "1"]


def run(out: Path, name: str, *args: str, nproc: int = 1, env: dict | None = None,
        torchrun: tuple[str, ...] = (), check: bool = True) -> subprocess.CompletedProcess:
    cmd = ([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
            *torchrun, "-m", "detect.train"] if nproc > 1 or torchrun
           else [sys.executable, "-m", "detect.train"])
    e = {**os.environ, "OMP_NUM_THREADS": "2", "AUTODRIVE_PG_TIMEOUT_S": "60", **(env or {})}
    p = subprocess.run([*cmd, *CPU, "--out", str(out), "--name", name, *args], env=e,
                       capture_output=True, text=True, timeout=600, check=False)
    if check and p.returncode:
        raise AssertionError(f"exit {p.returncode}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p


def log(out: Path, name: str) -> list[dict]:
    return [json.loads(x) for x in (out / name / "log.jsonl").read_text().splitlines()]


def weights(out: Path, name: str) -> dict:
    return torch.load(out / name / "model.pt", map_location="cpu")


def assert_same_weights(a: dict, b: dict, atol: float = 0.0) -> None:
    assert a.keys() == b.keys()
    for k, v in a.items():
        if v.is_floating_point():
            torch.testing.assert_close(v, b[k], atol=atol, rtol=0, msg=k)
        else:
            assert torch.equal(v, b[k]), k


def seen(out: Path, name: str, world: int) -> dict[int, list[int]]:
    """Samples trained on per epoch, over every rank."""
    by_epoch: dict[int, list[int]] = {}
    for r in range(world):
        for ln in (out / name / f"samples-rank{r}.jsonl").read_text().splitlines():
            rec = json.loads(ln)
            by_epoch.setdefault(rec["epoch"], []).extend(rec["samples"])
    return by_epoch


# --- the sampler -----------------------------------------------------------------------------

@pytest.mark.parametrize("world,accumulate", [(1, 1), (2, 1), (3, 2), (8, 1)])
def test_sampler_covers_each_sample_once_per_epoch(world, accumulate):
    n, batch = 103, 4
    ranks = [ShardedBatchSampler(n, batch, world, r, accumulate, seed=5) for r in range(world)]
    per_epoch = []
    for epoch in range(3):
        got = []
        for s in ranks:
            s.set_epoch(epoch)
            got += [i for b in s for i, e in b if e == epoch]
        assert len(got) == len(set(got)) == ranks[0].steps_per_epoch * ranks[0].global_batch
        assert n - len(got) < ranks[0].global_batch  # only the remainder is dropped
        per_epoch.append(got)
    assert per_epoch[0] != per_epoch[1]  # reshuffled every epoch


def test_sampler_layout_is_the_same_at_every_world_size():
    """2 ranks x 1 micro-batch and 1 rank x 2 micro-batches train on the same samples at
    each step, in the same order of slots."""
    a = [ShardedBatchSampler(64, 4, 2, r, 1, seed=1) for r in range(2)]
    b = ShardedBatchSampler(64, 4, 1, 0, 2, seed=1)
    for step in range(a[0].steps_per_epoch):
        two_ranks = a[0].step_indices(3, step)[0] + a[1].step_indices(3, step)[0]
        assert two_ranks == [i for mb in b.step_indices(3, step) for i in mb]


def test_sampler_resumes_mid_epoch():
    s = ShardedBatchSampler(50, 2, 2, 1, 1, seed=0)
    s.set_epoch(4)
    full = list(s)
    s.set_epoch(4, start_step=5)
    assert list(s) == full[5:]
    assert len(list(s)) == len(full)  # start_step applies to one iteration only


def test_lr_scaling_rules():
    assert scaled_lr(1e-3, 4, "sqrt") == 1e-3
    assert scaled_lr(1e-3, 32, "sqrt") == pytest.approx(1e-3 * 8 ** 0.5)
    assert scaled_lr(1e-3, 32, "linear") == pytest.approx(8e-3)
    assert scaled_lr(1e-3, 32, "none") == 1e-3


def test_global_normalizers_make_shards_sum_to_the_whole_batch():
    """Loss of a batch == sum of its two halves' losses when each half divides by the whole
    batch's object counts (what DDP needs; per-half counts would not add up)."""
    ds = SyntheticDetection(8, train=False, layout="split", extent=12.8)
    torch.manual_seed(0)
    model = PillarDetector("split", 12.8).eval()  # eval: BatchNorm independent of batch makeup
    whole = collate([ds[i] for i in range(4)])
    halves = [collate([ds[i] for i in range(2)]), collate([ds[i] for i in range(2, 4)])]
    with torch.no_grad():
        ref, _ = total_loss(model(whole["points"], 4), whole)
        norms = sum(normalizers(h["targets"]) for h in halves)
        parts = [total_loss(model(h["points"], 2), h, norms)[0] for h in halves]
        local = [total_loss(model(h["points"], 2), h)[0] for h in halves]
    torch.testing.assert_close(sum(parts), ref, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(sum(local) / 2, ref, rtol=1e-3)  # what the naive average gives


# --- the CLI on two CPU ranks ------------------------------------------------------------------

@pytest.fixture(scope="module")
def out(tmp_path_factory):
    return tmp_path_factory.mktemp("ddp")


def test_two_ranks_match_one_rank_accumulating(out):
    """Same global batch (2 x 2): first-step loss and gradients, and the weights after 6
    steps, agree to float32 reduction-order noise. Not the BatchNorm running statistics:
    DDP broadcasts rank 0's buffers (its micro-batch only) at every forward, accumulation
    updates them from both micro-batches. They only matter at eval, and they're what
    --sync-bn would change."""
    common = ["--fixture", "24", "--batch-size", "2", "--steps", "6", "--stride", "split", "--no-eval"]
    run(out, "acc2", *common, "--accumulate", "2", "--dump-grads", str(out / "g1.pt"))
    run(out, "ddp2", *common, "--dump-grads", str(out / "g2.pt"), nproc=2)
    la, lb = log(out, "acc2"), log(out, "ddp2")
    assert [r["global_batch"] for r in (la[0], lb[0])] == [4, 4]
    np.testing.assert_allclose([r["loss"] for r in la], [r["loss"] for r in lb], rtol=1e-4)
    ga, gb = torch.load(out / "g1.pt"), torch.load(out / "g2.pt")
    for k in ga:
        torch.testing.assert_close(gb[k], ga[k], rtol=1e-4, atol=1e-6, msg=k)
    a, b = weights(out, "acc2"), weights(out, "ddp2")
    params = [k for k, _ in PillarDetector("split", 12.8).named_parameters()]
    assert_same_weights({k: a[k] for k in params}, {k: b[k] for k in params}, atol=1e-5)


def test_resume_after_a_crash_matches_an_uninterrupted_run(out):
    """One process, 20 samples / batch 2 = 10 steps per epoch, 14 steps, a checkpoint every
    3: killed after step 7, rerun resumes from step 6 (mid-epoch 0) and crosses into epoch 1.
    Final weights identical; every sample trained on once per epoch."""
    common = ["--fixture", "20", "--batch-size", "2", "--steps", "14", "--ckpt-every", "3",
              "--no-eval", "--trace-samples"]
    run(out, "whole", *common)
    first = run(out, "killed", *common, env={"AUTODRIVE_FAIL_AT_STEP": "7"}, check=False)
    assert first.returncode == 17 and "injected failure after step 7" in first.stdout
    assert not (out / "killed" / "model.pt").exists()
    second = run(out, "killed", *common, env={"AUTODRIVE_FAIL_AT_STEP": "7"})
    assert "resuming from step-00000006.pt: step 6, epoch 0 step 6" in second.stdout
    assert_same_weights(weights(out, "whole"), weights(out, "killed"))
    assert [r["loss"] for r in log(out, "whole")] == [r["loss"] for r in log(out, "killed")]
    by_epoch = seen(out, "killed", 1)
    assert sorted(by_epoch[0]) == list(range(20)) and len(set(by_epoch[1])) == len(by_epoch[1]) == 8
    assert by_epoch == seen(out, "whole", 1)
    assert json.loads((out / "killed" / "config.json").read_text())["resumes"] == [6]


def test_torchrun_restarts_two_ranks_after_one_dies(out):
    """Rank 1 dies after step 5; torchrun (--max-restarts 1) restarts both ranks, they resume
    from step 4 and finish with the uninterrupted 2-rank run's weights."""
    common = ["--fixture", "24", "--batch-size", "2", "--steps", "9", "--ckpt-every", "4",
              "--no-eval", "--trace-samples"]
    run(out, "ddp-whole", *common, nproc=2)
    p = run(out, "ddp-killed", *common, nproc=2, torchrun=("--max-restarts=1",),
            env={"AUTODRIVE_FAIL_AT_STEP": "5", "AUTODRIVE_FAIL_RANK": "1"})
    assert "injected failure after step 5" in p.stdout and "resuming from step-00000004.pt" in p.stdout
    assert_same_weights(weights(out, "ddp-whole"), weights(out, "ddp-killed"))
    by_epoch = seen(out, "ddp-killed", 2)
    assert sorted(by_epoch[0]) == list(range(24))
    assert by_epoch == seen(out, "ddp-whole", 2)
