"""M5's labeling-budget experiment: which training scenes to "label" next.

    uv run python -m detect.select seed --pool train --n 75 --seed 0 > seed0.txt
    uv run python -m detect.select random --pool train --exclude seed0.txt --n 75 --seed 0

Every strategy picks from the same pool (train scenes not yet selected) and returns scene
names, one per line, which detect.train takes as `--train @file`. Val is never a pool.

Strategies:
- seed / random: uniform without replacement (seeded). Random is the baseline everything
  else must beat at equal budget (docs/PLAN.md, M5 step 4).
- mined: scenes ranked by M4's search for the round-0 model's weakest slices (added with M4).
- uncertain: scenes where the round-0 model is least confident (added after round 0).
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


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("strategy", choices=["seed", "random"])
    ap.add_argument("--pool", default="train")
    ap.add_argument("--exclude", help="file of scenes already selected")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    candidates = pool(args.pool, read_scenes(args.exclude))
    # seed and random are the same draw; the names say which round they're for. Different
    # offsets keep round 1's random draw independent of round 0's.
    offset = 0 if args.strategy == "seed" else 1_000
    sys.stdout.write("\n".join(random_scenes(candidates, args.n, args.seed + offset)) + "\n")


if __name__ == "__main__":
    main()
