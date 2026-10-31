"""Scenario search over keyframes, and how precise it is against weak labels.

    uv run python -m mining.search               # the evaluation table, as Markdown
    uv run python -m mining.search --query "rain on the windshield" --top 20

A keyframe's CLIP score for a text query is the max over its 6 cameras' cosine similarity.
Three ways to answer a scenario query:
- clip: rank every keyframe by CLIP score.
- structured: keep keyframes whose annotation features pass a filter (mart.fct_keyframe_
  features), in a fixed order: no notion of "how much" it matches.
- hybrid: the structured filter, then rank the survivors by CLIP score.

Weak ground truth: the description-derived scene flags (night, rain) and box counts. They
judge whole scenes, so a hit is "the keyframe's scene is labelled night", not "this image
looks dark"; precision@k is reported with a Wilson 95% interval, and with the number of
distinct scenes in the top k (neighbouring keyframes of one scene are near-duplicates).
"""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
from dotenv import load_dotenv


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class Query:
    name: str
    text: str            # what CLIP sees
    label: str           # SQL over fct_keyframe_features: the weak ground truth
    structured: str      # SQL filter: what annotations alone can say
    structured_order: str = "sample_token"


QUERIES = [
    Query("night", "a dark street at night, lit by street lights and headlights",
          "is_night", "false"),
    Query("rain", "a rainy day, wet road, raindrops on the camera lens", "is_rain", "false"),
    Query("pedestrians crossing at night",
          "pedestrians crossing the street at night",
          "is_night and n_ped_20m >= 3", "n_ped_20m >= 3", "n_ped_20m desc, sample_token"),
    Query("pedestrians in the rain", "people walking with umbrellas in the rain",
          "is_rain and n_ped_20m >= 3", "n_ped_20m >= 3", "n_ped_20m desc, sample_token"),
    Query("cyclist next to the car", "a cyclist riding next to the car",
          "n_cyclists_40m >= 1 and nearest_object_m < 10", "n_cyclists_40m >= 1",
          "n_cyclists_40m desc, sample_token"),
]


class Index:
    """Keyframe features plus per-keyframe CLIP scores for any text."""

    def __init__(self, db: str, clip_path: Path):
        import lance
        self.con = duckdb.connect(db, read_only=True)
        t = lance.dataset(str(clip_path)).to_table()
        self.tokens = np.array(t.column("sample_token").to_pylist())
        self.emb = np.stack(t.column("embedding").to_numpy(zero_copy_only=False)).astype(np.float32)
        self.keyframes, self.row = np.unique(self.tokens, return_inverse=True)

    def clip_scores(self, text: str) -> dict[str, float]:
        from mining.embed import text_embedding
        sims = self.emb @ text_embedding([text])[0]
        best = np.full(len(self.keyframes), -np.inf)
        np.maximum.at(best, self.row, sims)
        return dict(zip(self.keyframes, best))

    def features(self, where: str = "true", order: str = "sample_token"):
        return self.con.execute(
            f"select sample_token, scene_name from mart.fct_keyframe_features "
            f"where sample_token in (select unnest(?)) and ({where}) order by {order}",
            [self.keyframes.tolist()]).fetchall()

    def labels(self, label: str) -> dict[str, bool]:
        return dict(self.con.execute(
            f"select sample_token, ({label}) from mart.fct_keyframe_features "
            f"where sample_token in (select unnest(?))", [self.keyframes.tolist()]).fetchall())

    def rank(self, q: Query, method: str) -> list[tuple[str, str]]:
        if method == "structured":
            return [] if q.structured == "false" else self.features(q.structured, q.structured_order)
        scores = self.clip_scores(q.text)
        rows = self.features() if method == "clip" else (
            [] if q.structured == "false" else self.features(q.structured))
        return sorted(rows, key=lambda r: -scores[r[0]])


def evaluate(index: Index, queries=QUERIES, ks=(20, 100)) -> list[dict]:
    out = []
    for q in queries:
        truth = index.labels(q.label)
        base = np.mean(list(truth.values()))
        for method in ("clip", "structured", "hybrid"):
            ranked = index.rank(q, method)
            if not ranked:
                continue
            for k in ks:
                top = ranked[:k]
                hits = sum(truth[t] for t, _ in top)
                lo, hi = wilson(hits, len(top))
                out.append({"query": q.name, "method": method, "k": k, "n": len(top),
                            "precision": hits / len(top), "lo": lo, "hi": hi,
                            "scenes": len({s for _, s in top}), "base_rate": base})
    return out


def main(argv=None) -> None:
    load_dotenv()
    from mining.embed import out_path
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--query")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args(argv)
    index = Index(args.db, out_path(args.db))
    if args.query:
        scores = index.clip_scores(args.query)
        for t, s in sorted(scores.items(), key=lambda kv: -kv[1])[:args.top]:
            print(f"{s:.3f}  {t}")
        return
    print("| query | method | k | precision@k [95% CI] | distinct scenes | base rate |")
    print("|---|---|---|---|---|---|")
    for r in evaluate(index):
        print(f"| {r['query']} | {r['method']} | {r['k']} | {r['precision']:.2f} "
              f"[{r['lo']:.2f}, {r['hi']:.2f}] | {r['scenes']} | {r['base_rate']:.3f} |")


if __name__ == "__main__":
    main()
