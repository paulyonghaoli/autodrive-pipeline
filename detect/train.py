"""Train the pillar detector on some scenes, evaluate it on others.

    uv run python -m detect.train --train mini_train --val mini_val --epochs 20
    uv run python -m detect.train --train scene-0061 --val scene-0061 --no-augment --steps 400

--train / --val take a split name from detect/splits.json, a comma-separated list of scene
names, or @file with one scene per line (how M5's selection strategies hand over a training
set). Writes to $DATA_OUT/detect_runs/<name>/: config.json, log.jsonl (loss, samples/s, GPU
data-wait fraction), model.pt, predictions.npz and metrics.json (our nuScenes metric,
detect.metric, which tests check against the devkit).
"""

import argparse
import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from detect.boxes import CLASSES, BoxSet, default_attribute, filter_eval, ground_truth
from detect.data import LAYOUTS, DetectionDataset, available_scenes, collate
from detect.index import index_path
from detect.loss import decode_heads, total_loss
from detect.metric import Evaluation
from detect.model import PillarDetector
from detect.splits import scenes as split_scenes


def resolve_scenes(spec: str) -> list[str]:
    if spec.startswith("@"):
        return [s.strip() for s in Path(spec[1:]).read_text().splitlines() if s.strip()]
    if spec.startswith("scene-"):
        return spec.split(",")
    return split_scenes(spec)


def to_global(dets: list[dict], rows: list[dict], tokens: list[str]) -> BoxSet:
    """Ego-frame detections -> a BoxSet in the global frame, for detect.metric."""
    sample, name, xyz, wlh, yaw, vel, attr, score, dist = ([] for _ in range(9))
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
        dist.append(np.hypot(c[:, 0] - t[0], c[:, 1] - t[1]))
    cat = np.concatenate
    n = sum(len(s) for s in sample)
    return BoxSet(tokens, cat(sample).astype(np.int64), cat(name).astype(str), cat(xyz),
                  cat(wlh), cat(yaw), cat(vel), cat(attr).astype(str), cat(score),
                  np.full(n, -1), cat(dist))


@torch.no_grad()
def predict(model, ds: DetectionDataset, args) -> list[dict]:
    model.eval()
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, pin_memory=True)
    dets = []
    for batch in loader:
        pts = batch["points"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(pts, len(batch["index"]))
        dets += decode_heads(outputs, ds.heads)
    return dets


def evaluate(dets: list[dict], ds: DetectionDataset, db: str) -> dict:
    con = duckdb.connect(db, read_only=True)
    tokens = [r["sample_token"] for r in ds.rows]
    gt = ground_truth(con, tokens)
    pred = to_global(dets, ds.rows, tokens)
    ev = Evaluation(filter_eval(gt, gt.racks, ground_truth=True),
                    filter_eval(pred, gt.racks, ground_truth=False))
    return ev.score()


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--name", help="run directory name (default: a timestamp)")
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, help="train for this many steps instead of --epochs")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--stride", default="4", choices=LAYOUTS,
                    help="output stride: 4 = 0.8 m heatmap cells, 2 = 0.4 m, split = 0.4 m "
                         "for the small classes and 0.8 m for the vehicles")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    out = Path(os.environ["DATA_OUT"]) / "detect_runs" / (args.name or time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    index = index_path(args.db)
    requested = {"train": resolve_scenes(args.train), "val": resolve_scenes(args.val)}
    on_disk = available_scenes(index)
    train_scenes = [x for x in requested["train"] if x in on_disk]
    val_scenes = [x for x in requested["val"] if x in on_disk]
    for split, used in (("train", train_scenes), ("val", val_scenes)):
        if len(used) < len(requested[split]):
            print(f"{split}: {len(used)} of {len(requested[split])} scenes have their lidar on disk; "
                  "using those", flush=True)
        if not used:
            raise SystemExit(f"no {split} scenes on disk")
    train_ds = DetectionDataset(index, train_scenes, train=not args.no_augment,
                                n_sweeps=args.sweeps, layout=args.stride, seed=args.seed)
    val_ds = DetectionDataset(index, val_scenes, train=False, n_sweeps=args.sweeps,
                              layout=args.stride)
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "train_scenes": train_scenes, "val_scenes": val_scenes,
         "requested_train_scenes": len(requested["train"]),
         "requested_val_scenes": len(requested["val"]),
         "train_keyframes": len(train_ds), "val_keyframes": len(val_ds), "index": str(index)},
        indent=1))

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, collate_fn=collate, pin_memory=True,
                        drop_last=True, persistent_workers=args.workers > 0)
    steps = args.steps or args.epochs * len(loader)
    model = PillarDetector(args.stride).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                                pct_start=0.4, div_factor=10)
    log = (out / "log.jsonl").open("w")
    step, epoch, t_wait, t0 = 0, 0, 0.0, time.perf_counter()
    window = {"loss": [], "heatmap": [], "reg": []}
    model.train()
    while step < steps:
        train_ds.epoch = epoch  # a fresh augmentation draw per epoch
        it = iter(loader)
        while step < steps:
            tw = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            t_wait += time.perf_counter() - tw
            batch["points"] = batch["points"].cuda(non_blocking=True)
            batch["targets"] = [{k: v.cuda(non_blocking=True) for k, v in t.items()}
                                for t in batch["targets"]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(batch["points"], len(batch["index"]))
            loss, parts = total_loss(outputs, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 35)
            opt.step()
            sched.step()
            step += 1
            window["loss"].append(loss.item())
            for k, v in parts.items():
                window[k].append(v)
            if step % args.log_every == 0 or step == steps:
                torch.cuda.synchronize()
                el = time.perf_counter() - t0
                rec = {"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0],
                       **{k: float(np.mean(v)) for k, v in window.items()},
                       "samples_per_s": len(window["loss"]) * args.batch_size / el,
                       "data_wait_fraction": t_wait / el}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"step {step}/{steps} ep {epoch} loss {rec['loss']:.3f} "
                      f"(hm {rec['heatmap']:.3f} reg {rec['reg']:.3f}) "
                      f"{rec['samples_per_s']:.1f} samples/s, data wait {rec['data_wait_fraction']:.0%}",
                      flush=True)
                window = {k: [] for k in window}
                t_wait, t0 = 0.0, time.perf_counter()
        epoch += 1
    torch.save(model.state_dict(), out / "model.pt")

    dets = predict(model, val_ds, args)
    np.savez_compressed(out / "predictions.npz", **{
        f"{r['sample_token']}/{k}": d[k] for r, d in zip(val_ds.rows, dets) for k in d})
    metrics = evaluate(dets, val_ds, args.db)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"mAP {metrics['mAP']:.4f}  NDS {metrics['NDS']:.4f}  "
          + "  ".join(f"{c} {v:.3f}" for c, v in metrics["AP"].items()))
    print(out)


if __name__ == "__main__":
    main()
