"""M5's labeling-budget experiment: which training scenes to "label" next.

    uv run python -m detect.select seed --pool train --n 75 --seed 0 > seed0.txt
    uv run python -m detect.select random --pool train --exclude seed0.txt --n 75 --seed 0

Every strategy picks from the same pool (train scenes not yet selected) and returns scene
names, one per line, which detect.train takes as `--train @file`. Val is never a pool.

Strategies:
- seed / random: uniform without replacement (seeded). Random is the baseline everything
  else must beat at equal budget (docs/PLAN.md, M5 step 4).
- mined: scenes ranked by CLIP text search (M4's embeddings) for the round-0 model's weakest
  slices. Pool scenes are "unlabeled", so mining may use only what exists before labeling:
  camera images (CLIP) and log metadata. It must not use the pool's boxes or the
  description flags that define the evaluation slices; it gets text queries only.
- uncertain: scenes where the round-0 model is least sure: per keyframe, the mean binary
  entropy of its 50 highest-scoring detections; per scene, the mean over keyframes. Uses
  the round-0 model's predictions on the pool, not the pool's labels.

    uv run python -m detect.select mined --exclude seed0.txt --n 75 \
        --query "a rainy day, wet road, raindrops on the camera lens" --query "a cyclist"
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from detect.splits import scenes as split_scenes


def read_scenes(path: str | None) -> list[str]:
    if not path:
        return []
    return [s.strip() for s in Path(path).read_text().splitlines() if s.strip()]


def pool(split: str, exclude: list[str]) -> list[str]:
    taken = set(exclude)
    if taken & set(split_scenes("val")):
        raise ValueError("val scenes can never be selected or excluded from a training pool")
    return [s for s in split_scenes(split) if s not in taken]


def random_scenes(candidates: list[str], n: int, seed: int) -> list[str]:
    if n > len(candidates):
        raise ValueError(f"asked for {n} scenes, only {len(candidates)} in the pool")
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(candidates, size=n, replace=False).tolist())


def scene_scores(clip_path: Path, text: str, top: int = 5) -> dict[str, float]:
    """Per scene: the mean of its `top` best keyframe scores, a keyframe's score being the
    max over its cameras of CLIP similarity to `text`. Top-k, not the max, so one odd
    frame doesn't select a scene; not the mean, so a scene that matches for a few seconds
    of its 20 still counts."""
    import lance

    from mining.embed import text_embedding
    t = lance.dataset(str(clip_path)).to_table(columns=["sample_token", "scene_name", "embedding"])
    sims = np.stack(t.column("embedding").to_numpy(zero_copy_only=False)) @ text_embedding([text])[0]
    keyframe: dict[str, tuple[str, float]] = {}
    for tok, scene, v in zip(t.column("sample_token").to_pylist(), t.column("scene_name").to_pylist(), sims):
        if tok not in keyframe or v > keyframe[tok][1]:
            keyframe[tok] = (scene, float(v))
    per_scene: dict[str, list[float]] = {}
    for scene, v in keyframe.values():
        per_scene.setdefault(scene, []).append(v)
    return {sc: float(np.mean(sorted(v)[-top:])) for sc, v in per_scene.items()}


def mined_scenes(candidates: list[str], n: int, queries: list[str], clip_path: Path) -> list[str]:
    """Round-robin over the queries, each taking its best-ranked scene not yet taken, so
    every weak slice gets an equal share of the budget."""
    ranked = []
    for q in queries:
        sc = scene_scores(clip_path, q)
        ranked.append(sorted((c for c in candidates if c in sc), key=lambda c: -sc[c]))
    if sum(len(r) > 0 for r in ranked) == 0:
        raise ValueError("no pool scene has CLIP embeddings: run mining.embed first")
    chosen: list[str] = []
    pos = [0] * len(ranked)
    while len(chosen) < n:
        progressed = False
        for i, r in enumerate(ranked):
            while pos[i] < len(r) and r[pos[i]] in chosen:
                pos[i] += 1
            if pos[i] < len(r) and len(chosen) < n:
                chosen.append(r[pos[i]])
                progressed = True
        if not progressed:
            raise ValueError(f"only {len(chosen)} pool scenes have embeddings; asked for {n}")
    return sorted(chosen)


def uncertain_scenes(candidates: list[str], n: int, run: str, workers: int = 12) -> list[str]:
    import json
    import os

    import torch

    from detect.data import DetectionDataset, Grid, available_scenes
    from detect.model import PillarDetector
    from detect.train import predict

    run_dir = Path(os.environ["DATA_OUT"]) / "detect_runs" / run
    cfg = json.loads((run_dir / "config.json").read_text())
    on_disk = available_scenes(Path(cfg["index"]))
    grid = Grid(stride=cfg.get("stride", 4))
    ds = DetectionDataset(Path(cfg["index"]), [c for c in candidates if c in on_disk],
                          train=False, n_sweeps=cfg["sweeps"], grid=grid)
    model = PillarDetector(grid).cuda()
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cuda"))
    dets = predict(model, ds, argparse.Namespace(batch_size=8, workers=workers))
    per_scene: dict[str, list[float]] = {}
    for row, d in zip(ds.rows, dets):
        p = np.sort(d["scores"])[-50:].astype(np.float64).clip(1e-6, 1 - 1e-6)
        h = float(np.mean(-(p * np.log(p) + (1 - p) * np.log(1 - p)))) if len(p) else 0.0
        per_scene.setdefault(row["scene_name"], []).append(h)
    ranked = sorted(per_scene, key=lambda sc: -np.mean(per_scene[sc]))
    if len(ranked) < n:
        raise ValueError(f"only {len(ranked)} pool scenes on disk; asked for {n}")
    return sorted(ranked[:n])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("strategy", choices=["seed", "random", "mined", "uncertain"])
    ap.add_argument("--pool", default="train")
    ap.add_argument("--exclude", help="file of scenes already selected")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query", action="append", default=[], help="mined: a text query (repeat)")
    ap.add_argument("--db", default=None, help="mined: DuckDB whose CLIP embeddings to use")
    ap.add_argument("--model", help="uncertain: the round-0 run directory name")
    args = ap.parse_args(argv)
    candidates = pool(args.pool, read_scenes(args.exclude))
    if args.strategy == "mined":
        import os

        from dotenv import load_dotenv

        from mining.embed import out_path
        load_dotenv()
        if not args.query:
            raise SystemExit("mined needs at least one --query")
        clip = out_path(args.db or os.environ["DUCKDB_PATH"])
        sys.stdout.write("\n".join(mined_scenes(candidates, args.n, args.query, clip)) + "\n")
        return
    if args.strategy == "uncertain":
        from dotenv import load_dotenv
        load_dotenv()
        if not args.model:
            raise SystemExit("uncertain needs --model <round-0 run>")
        sys.stdout.write("\n".join(uncertain_scenes(candidates, args.n, args.model)) + "\n")
        return
    # seed and random are the same draw; the names say which round they're for. Different
    # offsets keep round 1's random draw independent of round 0's.
    offset = 0 if args.strategy == "seed" else 1_000
    sys.stdout.write("\n".join(random_scenes(candidates, args.n, args.seed + offset)) + "\n")


if __name__ == "__main__":
    main()
