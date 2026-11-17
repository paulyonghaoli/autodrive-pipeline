"""Train the pillar detector on some scenes, evaluate it on others; on one GPU or many.

    uv run python -m detect.train --train mini_train --val mini_val --epochs 20
    uv run python -m detect.train --train scene-0061 --val scene-0061 --no-augment --steps 400
    uv run torchrun --nproc_per_node 8 -m detect.train --train train --val val --name tv-8gpu

--train / --val take a split name from detect/splits.json, a comma-separated list of scene
names, or @file with one scene per line (how M5's selection strategies hand over a training
set). Writes to $DATA_OUT/detect_runs/<name>/: config.json, log.jsonl (loss, samples/s, GPU
data-wait fraction, the step's time split), timing.jsonl (the same split per rank),
checkpoints/, model.pt, predictions.npz and metrics.json (our nuScenes metric, detect.metric,
which tests check against the devkit).

Multi-GPU (M8): one process per GPU under torchrun, DistributedDataParallel, and the sampler
in detect.dist, which shards each global batch (batch-size x GPUs x accumulate) the same way
at every world size. The loss is normalized by the global batch's object counts, so one step
on N GPUs computes the same gradient as one GPU accumulating N micro-batches
(tests/test_ddp.py). The learning rate scales with the global batch by --lr-scale (default
sqrt, for AdamW), from --lr at batch 4. Only rank 0 logs, checkpoints and evaluates.

Fault tolerance: with --name, a restarted run resumes from the newest checkpoint in its run
directory, mid-epoch, with no sample repeated or skipped. `torchrun --max-restarts 3` restarts
every worker when one dies; they all resume from there.

--fixture N trains on N synthetic samples (detect.data.SyntheticDetection) with no data on
disk: the CPU tests run two ranks on gloo with it.
"""

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as torch_dist
from dotenv import load_dotenv
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from detect import checkpoint, dist
from detect.boxes import CLASSES, BoxSet, default_attribute
from detect.data import LAYOUTS, DetectionDataset, SyntheticDetection, available_scenes, collate
from detect.loss import decode_heads, normalizers, total_loss
from detect.model import PillarDetector
from detect.splits import scenes as split_scenes
from detect.timing import PHASES, GpuMonitor, StepTimer, comm_bench, summarize

PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def resolve_scenes(spec: str) -> list[str]:
    if spec.startswith("@"):
        return [s.strip() for s in Path(spec[1:]).read_text().splitlines() if s.strip()]
    if spec.startswith("scene-"):
        return spec.split(",")
    return split_scenes(spec)


def to_global(dets: list[dict], rows: list[dict], tokens: list[str]) -> BoxSet:
    """Ego-frame detections -> a BoxSet in the global frame, for detect.metric."""
    sample, name, xyz, wlh, yaw, vel, attr, score, dist_ = ([] for _ in range(9))
    for i, (d, r) in enumerate(zip(dets, rows)):
        T = np.asarray(r["T_global_ego"]).reshape(4, 4)
        b = d["boxes"].astype(np.float64)
        R, t = T[:3, :3], T[:3, 3]
        c = b[:, :3] @ R.T + t
        heading = np.column_stack([np.cos(b[:, 6]), np.sin(b[:, 6]), np.zeros(len(b))]) @ R.T
        v = np.column_stack([b[:, 7], b[:, 8], np.zeros(len(b))]) @ R.T
        sample.append(np.full(len(b), i))
        name.append(np.array([CLASSES[k] for k in d["labels"]], dtype=object))
        xyz.append(c)
        wlh.append(b[:, 3:6])
        yaw.append(np.arctan2(heading[:, 1], heading[:, 0]))
        vel.append(v[:, :2])
        attr.append(np.array([default_attribute(n, s) for n, s in
                              zip(name[-1], np.hypot(v[:, 0], v[:, 1]))], dtype=object))
        score.append(d["scores"].astype(np.float64))
        dist_.append(np.hypot(c[:, 0] - t[0], c[:, 1] - t[1]))
    cat = np.concatenate
    n = sum(len(s) for s in sample)
    return BoxSet(tokens, cat(sample).astype(np.int64), cat(name).astype(str), cat(xyz),
                  cat(wlh), cat(yaw), cat(vel), cat(attr).astype(str), cat(score),
                  np.full(n, -1), cat(dist_))


def autocast(device: torch.device, precision: str):
    dtype = PRECISIONS[precision]
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=dtype)


@torch.no_grad()
def predict(model, ds: DetectionDataset, args, device: torch.device | None = None) -> list[dict]:
    device = device or torch.device("cuda")
    model.eval()
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, pin_memory=device.type == "cuda")
    dets = []
    for batch in loader:
        pts = batch["points"].to(device, non_blocking=True)
        with autocast(device, getattr(args, "precision", "bf16")):
            outputs = model(pts, len(batch["index"]))
        dets += decode_heads(outputs, ds.heads)
    return dets


def evaluate(dets: list[dict], ds: DetectionDataset, db: str) -> dict:
    import duckdb

    from detect.boxes import filter_eval, ground_truth
    from detect.metric import Evaluation

    con = duckdb.connect(db, read_only=True)
    tokens = [r["sample_token"] for r in ds.rows]
    gt = ground_truth(con, tokens)
    pred = to_global(dets, ds.rows, tokens)
    ev = Evaluation(filter_eval(gt, gt.racks, ground_truth=True),
                    filter_eval(pred, gt.racks, ground_truth=False))
    return ev.score()


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", help="scenes to train on (required unless --fixture)")
    ap.add_argument("--val", help="scenes to evaluate on (required unless --fixture or --no-eval)")
    ap.add_argument("--fixture", type=int, metavar="N",
                    help="train on N synthetic samples instead of nuScenes (tests, smoke runs)")
    ap.add_argument("--fixture-extent", type=float, default=51.2,
                    help="half-width of the fixture's grid in metres (the CPU tests use 12.8)")
    ap.add_argument("--name", help="run directory name (default: a timestamp). With a name, "
                    "a rerun resumes from the run's newest checkpoint")
    ap.add_argument("--out", help="parent of the run directory (default $DATA_OUT/detect_runs)")
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--index", help="detection index parquet (default: next to --db)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, help="train for this many steps instead of --epochs")
    ap.add_argument("--batch-size", type=int, default=4, help="per GPU, per micro-batch")
    ap.add_argument("--accumulate", type=int, default=1,
                    help="micro-batches per optimizer step (global batch = batch x GPUs x this)")
    ap.add_argument("--workers", type=int, default=8, help="DataLoader workers per GPU")
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate at global batch 4")
    ap.add_argument("--lr-scale", default="sqrt", choices=("sqrt", "linear", "none"),
                    help="how the learning rate grows with the global batch (detect.dist.scaled_lr)")
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--stride", default="4", choices=LAYOUTS,
                    help="output stride: 4 = 0.8 m heatmap cells, 2 = 0.4 m, split = 0.4 m "
                         "for the small classes and 0.8 m for the vehicles")
    ap.add_argument("--precision", default="bf16", choices=tuple(PRECISIONS),
                    help="autocast dtype; fp16 adds a gradient scaler")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--sync-bn", action="store_true",
                    help="BatchNorm statistics over the global batch (CUDA only); default per GPU")
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="checkpoint every N steps (always at each epoch's end and at the end)")
    ap.add_argument("--no-resume", action="store_true", help="refuse to resume an existing run")
    ap.add_argument("--no-eval", action="store_true", help="skip prediction and the metric")
    ap.add_argument("--no-sync-steps", type=int, default=0,
                    help="benchmark: run the last N steps without the gradient all-reduce, to "
                         "measure its exposed cost (the weights diverge across GPUs; timing only)")
    ap.add_argument("--comm-bench", action="store_true",
                    help="time an all-reduce of the gradients' size before training")
    ap.add_argument("--profile-steps", help="torch profiler on rank 0 for steps A-B, e.g. 200-210")
    ap.add_argument("--nvtx", action="store_true", help="NVTX ranges per phase (for nsys)")
    # test hooks (tests/test_ddp.py): rank 0's gradients after the first step's backward,
    # and every rank's (epoch, step, sample indices)
    ap.add_argument("--dump-grads", help=argparse.SUPPRESS)
    ap.add_argument("--trace-samples", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.fixture is None and not args.train:
        ap.error("--train is required (or --fixture N)")
    if args.fixture is None and not args.no_eval and not args.val:
        ap.error("--val is required (or --no-eval)")
    return args


def run_name(args, env: dist.Env) -> str:
    """Every rank must agree on the directory: rank 0's timestamp, broadcast."""
    name = [args.name or time.strftime("%Y%m%d-%H%M%S")]
    if env.distributed:
        torch_dist.broadcast_object_list(name, src=0)
    return name[0]


def datasets(args, env: dist.Env):
    if args.fixture:
        kw = {"layout": args.stride, "seed": args.seed, "extent": args.fixture_extent}
        return (SyntheticDetection(args.fixture, train=not args.no_augment, **kw),
                SyntheticDetection(max(args.fixture // 4, 1), train=False, **kw), {})
    from detect.index import index_path
    index = Path(args.index) if args.index else index_path(args.db)
    requested = {"train": resolve_scenes(args.train),
                 "val": resolve_scenes(args.val) if args.val else []}
    found = [None]
    if env.main:  # one rank stats the ~300k lidar files
        found = [available_scenes(index)]
    if env.distributed:
        torch_dist.broadcast_object_list(found, src=0)
    on_disk = found[0]
    used = {k: [x for x in v if x in on_disk] for k, v in requested.items()}
    for split in ("train", "val") if requested["val"] else ("train",):
        if env.main and len(used[split]) < len(requested[split]):
            print(f"{split}: {len(used[split])} of {len(requested[split])} scenes have their "
                  "lidar on disk; using those", flush=True)
        if not used[split]:
            raise SystemExit(f"no {split} scenes on disk")
    train_ds = DetectionDataset(index, used["train"], train=not args.no_augment,
                                n_sweeps=args.sweeps, layout=args.stride, seed=args.seed)
    val_ds = (DetectionDataset(index, used["val"], train=False, n_sweeps=args.sweeps,
                               layout=args.stride) if used["val"] else None)
    meta = {"train_scenes": used["train"], "val_scenes": used["val"],
            "requested_train_scenes": len(requested["train"]),
            "requested_val_scenes": len(requested["val"]), "index": str(index)}
    return train_ds, val_ds, meta


def seed_worker(worker_id: int) -> None:
    """Per-rank, per-worker seeds for anything random in a worker that isn't keyed by
    (seed, epoch, index) (the augmentation is, so it's the same at every world size)."""
    info = torch.utils.data.get_worker_info()
    np.random.seed(info.seed % 2**32)


def maybe_fail(step: int, env: dist.Env, out: Path) -> None:
    """Fault injection for the resume tests and the cloud kill run: with
    AUTODRIVE_FAIL_AT_STEP=k, rank AUTODRIVE_FAIL_RANK (default the last) dies without
    cleanup after step k, once per run directory."""
    at = os.environ.get("AUTODRIVE_FAIL_AT_STEP")
    rank = int(os.environ.get("AUTODRIVE_FAIL_RANK", env.world - 1))
    marker = out / f".failed-at-{at}"
    if at and step == int(at) and env.rank == rank and not marker.exists():
        marker.touch()
        print(f"rank {env.rank}: injected failure after step {step}", flush=True)
        os._exit(17)


def truncate_log(p: Path, step: int) -> None:
    """Drop log lines past the checkpoint a run resumes from (they get written again)."""
    if p.exists():
        keep = [ln for ln in p.read_text().splitlines() if ln and json.loads(ln).get("step", 0) <= step]
        p.write_text("".join(ln + "\n" for ln in keep))


def main(argv=None) -> None:
    load_dotenv()
    args = parse_args(argv)
    env = dist.init(device=args.device)
    torch.manual_seed(args.seed)  # the same initial weights on every rank (DDP broadcasts anyway)
    out = Path(args.out or Path(os.environ["DATA_OUT"]) / "detect_runs") / run_name(args, env)
    if env.main:
        out.mkdir(parents=True, exist_ok=True)
    dist.barrier(env)

    train_ds, val_ds, meta = datasets(args, env)
    sampler = dist.ShardedBatchSampler(len(train_ds), args.batch_size, env.world, env.rank,
                                       args.accumulate, seed=args.seed)
    cuda = env.device.type == "cuda"
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.workers,
                        collate_fn=collate, pin_memory=cuda, persistent_workers=args.workers > 0,
                        worker_init_fn=seed_worker)
    steps = args.steps or args.epochs * sampler.steps_per_epoch
    lr = dist.scaled_lr(args.lr, sampler.global_batch, args.lr_scale)

    extent = args.fixture_extent if args.fixture else 51.2
    model = PillarDetector(args.stride, extent).to(env.device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    net = (DistributedDataParallel(model, device_ids=[env.local_rank] if cuda else None,
                                   gradient_as_bucket_view=True)
           if env.distributed else model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.4, div_factor=10)
    scaler = torch.amp.GradScaler(env.device.type, enabled=args.precision == "fp16")

    config = {**vars(args), **meta, "world_size": env.world, "global_batch": sampler.global_batch,
              "scaled_lr": lr, "steps_total": steps, "steps_per_epoch": sampler.steps_per_epoch,
              "train_keyframes": len(train_ds), "val_keyframes": len(val_ds) if val_ds else 0,
              "params": n_params, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(env.device) if cuda else "cpu"}

    step, epoch, epoch_step = 0, 0, 0
    ckpt = None if args.no_resume or not args.name else checkpoint.latest(out)
    if ckpt is not None:
        state = checkpoint.load(ckpt, env)
        if (state["global_batch"], state["seed"], state["n"]) != (sampler.global_batch, args.seed, len(train_ds)):
            raise SystemExit(f"{ckpt}: saved for global batch {state['global_batch']}, seed "
                             f"{state['seed']}, {state['n']} samples; this run differs")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, epoch, epoch_step = state["step"], state["epoch"], state["epoch_step"]
        if env.main:
            print(f"resuming from {ckpt.name}: step {step}, epoch {epoch} step {epoch_step}", flush=True)
            truncate_log(out / "log.jsonl", step)
            truncate_log(out / "timing.jsonl", step)
        if args.trace_samples:
            truncate_log(out / f"samples-rank{env.rank}.jsonl", step)
    elif env.main and args.name and (out / "model.pt").exists() and args.no_resume:
        raise SystemExit(f"{out} already has a finished run")
    if env.main:
        resumes = json.loads((out / "config.json").read_text()).get("resumes", []) if ckpt else []
        config["resumes"] = [*resumes, step] if ckpt else []
        (out / "config.json").write_text(json.dumps(config, indent=1))

    def save_checkpoint() -> dict:
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                 "step": step, "epoch": epoch, "epoch_step": epoch_step,
                 "global_batch": sampler.global_batch, "seed": args.seed, "n": len(train_ds)}
        return checkpoint.save(out, state, env)

    if args.comm_bench and env.distributed:
        cb = comm_bench(n_params, env.device)
        if env.main:
            (out / "comm_bench.json").write_text(json.dumps({**cb, "world": env.world}, indent=1))
            print(f"all-reduce of {cb['allreduce_bytes'] / 1e6:.1f} MB: {cb['allreduce_s'] * 1e3:.2f} ms, "
                  f"bus bandwidth {cb['busbw_GBps']:.1f} GB/s", flush=True)

    profiler = None
    if args.profile_steps and env.main:
        a, b = (int(x) for x in args.profile_steps.split("-"))
        acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if cuda else [])
        profiler = torch.profiler.profile(activities=acts, record_shapes=False,
                                          schedule=torch.profiler.schedule(wait=max(a - step - 1, 0), warmup=1,
                                                                           active=b - a, repeat=1))
        profiler.start()

    log = (out / "log.jsonl").open("a") if env.main else None
    timing_log = (out / "timing.jsonl").open("a") if env.main else None
    trace = (out / f"samples-rank{env.rank}.jsonl").open("a") if args.trace_samples else None
    timer = StepTimer(env.device, nvtx=args.nvtx)
    gpu = GpuMonitor(env.device)
    sums = torch.zeros(3, dtype=torch.float64, device=env.device)  # loss, heatmap, reg
    n_window, t0, extra = 0, time.perf_counter(), {}
    first_nosync = steps - args.no_sync_steps
    net.train()
    opt.zero_grad(set_to_none=True)

    def flush_window(mode: str) -> None:
        nonlocal sums, n_window, t0, extra
        steps_t = timer.collect()
        wall = time.perf_counter() - t0
        mine = summarize(steps_t, wall)
        keys = ["step_s", *(f"{p}_s" for p in PHASES)]
        vec = torch.tensor([mine[k] for k in keys], dtype=torch.float64, device=env.device)
        allv = [torch.zeros_like(vec) for _ in range(env.world)]
        if env.distributed:
            torch_dist.all_gather(allv, vec)
        else:
            allv = [vec]
        totals = dist.all_reduce_sum(sums.clone(), env) / max(n_window, 1)
        gpu_w = gpu.window()
        if env.main:
            per_rank = torch.stack(allv).cpu().numpy()
            frac = per_rank[:, 1:] / per_rank[:, :1]
            rec = {"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0],
                   "loss": float(totals[0]), "heatmap": float(totals[1]), "reg": float(totals[2]),
                   "samples_per_s": n_window * sampler.global_batch / wall,
                   "data_wait_fraction": float(frac[0, 0]),
                   "data_wait_fraction_max": float(frac[:, 0].max()),
                   "mode": mode, "world": env.world, "global_batch": sampler.global_batch,
                   **{k: float(v) for k, v in zip(keys, per_rank.mean(0))}, **gpu_w, **extra}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            for r, row in enumerate(per_rank):
                timing_log.write(json.dumps({"step": step, "rank": r, "mode": mode,
                                             **dict(zip(keys, map(float, row)))}) + "\n")
            timing_log.flush()
            print(f"step {step}/{steps} ep {epoch} loss {rec['loss']:.3f} "
                  f"(hm {rec['heatmap']:.3f} reg {rec['reg']:.3f}) "
                  f"{rec['samples_per_s']:.1f} samples/s, data wait {rec['data_wait_fraction']:.0%}"
                  f" (max {rec['data_wait_fraction_max']:.0%}), step {rec['step_s'] * 1e3:.0f} ms"
                  + (f" [{mode}]" if mode != "sync" else ""), flush=True)
        sums.zero_()
        n_window, t0, extra = 0, time.perf_counter(), {}

    while step < steps:
        sampler.set_epoch(epoch, epoch_step)
        it = iter(loader)
        while step < steps and epoch_step < sampler.steps_per_epoch:
            mode = "nosync" if step >= first_nosync and env.distributed else "sync"
            timer.start_step()
            micro = []
            for _ in range(args.accumulate):
                tw = time.perf_counter()
                micro.append(next(it))
                timer.host("data_wait", time.perf_counter() - tw)
            timer.begin("norm_sync")
            norms = sum(normalizers(b["targets"]) for b in micro).to(env.device)
            norms = dist.all_reduce_sum(norms, env)
            timer.end()
            for m, batch in enumerate(micro):
                timer.begin("h2d")
                pts = batch["points"].to(env.device, non_blocking=True)
                batch["targets"] = [{k: v.to(env.device, non_blocking=True) for k, v in t.items()}
                                    for t in batch["targets"]]
                timer.end()
                timer.begin("forward")
                with autocast(env.device, args.precision):
                    outputs = net(pts, len(batch["index"]))
                loss, parts = total_loss(outputs, batch, norms)
                timer.end()
                timer.begin("backward")
                last = m == args.accumulate - 1
                sync = env.distributed and last and mode == "sync"
                with net.no_sync() if env.distributed and not sync else contextlib.nullcontext():
                    # DDP averages gradients over ranks; the loss is already over the global
                    # batch's objects, so scale back up to a sum
                    scaler.scale(loss * env.world).backward()
                timer.end()
                sums += torch.stack([loss.detach(), parts["heatmap"], parts["reg"]]).to(sums.dtype)
            if args.dump_grads and step == 0 and env.main:
                torch.save({k: p.grad.detach().cpu().clone() for k, p in model.named_parameters()},
                           args.dump_grads)
            timer.begin("optimizer")
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 35)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            timer.end()
            timer.end_step()
            step += 1
            epoch_step += 1
            n_window += 1
            if trace:
                trace.write(json.dumps({"step": step, "epoch": epoch, "samples":
                                        [int(i) for b in micro for i in b["index"]]}) + "\n")
                trace.flush()
            if profiler is not None:
                profiler.step()
            end_of_epoch = epoch_step == sampler.steps_per_epoch
            if args.ckpt_every and step % args.ckpt_every == 0 and not end_of_epoch and step < steps:
                extra = save_checkpoint()
            if (step % args.log_every == 0 or step == steps or step == first_nosync) and n_window:
                flush_window(mode)
            maybe_fail(step, env, out)
        if epoch_step == sampler.steps_per_epoch:
            epoch, epoch_step = epoch + 1, 0
            if step < steps:
                extra = save_checkpoint()
    if n_window:
        flush_window(mode)
    info = save_checkpoint()
    gpu.stop()
    if profiler is not None:
        profiler.stop()
        write_profile(profiler, out / "profile")
    if env.main:
        print(f"final checkpoint: {info.get('ckpt_mb', 0):.1f} MB in "
              f"{info.get('ckpt_write_s', 0):.2f} s", flush=True)
        log.close()
        timing_log.close()
        torch.save(model.state_dict(), out / "model.pt")
    # Other ranks are done; rank 0 evaluates alone, so nothing waits on a collective that
    # could time out while it does.
    dist.barrier(env)
    dist.shutdown(env)
    if not env.main or args.no_eval or val_ds is None:
        return
    dets = predict(model, val_ds, args, env.device)
    np.savez_compressed(out / "predictions.npz", **{
        f"{r['sample_token']}/{k}": d[k] for r, d in zip(val_ds.rows, dets) for k in d})
    if args.fixture:
        print(out)
        return
    metrics = evaluate(dets, val_ds, args.db)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"mAP {metrics['mAP']:.4f}  NDS {metrics['NDS']:.4f}  "
          + "  ".join(f"{c} {v:.3f}" for c, v in metrics["AP"].items()))
    print(out)


def write_profile(prof, out: Path) -> None:
    """The trace (open in Perfetto or chrome://tracing) and the top kernels / ops by GPU time,
    with NCCL kernels totalled separately."""
    out.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(out / "trace.pt.trace.json"))
    avg = prof.key_averages()
    (out / "top_ops.txt").write_text(avg.table(sort_by="self_device_time_total", row_limit=40))
    nccl = sum(e.self_device_time_total for e in avg if "nccl" in e.key.lower())
    total = sum(e.self_device_time_total for e in avg)
    (out / "summary.json").write_text(json.dumps(
        {"device_time_us": total, "nccl_device_time_us": nccl,
         "nccl_fraction": nccl / total if total else 0.0}, indent=1))


if __name__ == "__main__":
    main()
