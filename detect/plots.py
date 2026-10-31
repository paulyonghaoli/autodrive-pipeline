"""M5's chart: per-class AP on nuScenes val for each heatmap-head layout.

    uv run python -m detect.plots      # from a directory whose .env is trainval

Reads $DATA_OUT/detect_runs/<run>/metrics.json for the runs in RUNS that exist; writes
docs/results/m5_ap_by_head.png.
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from detect.boxes import CLASSES

OUT = Path(__file__).parents[1] / "docs" / "results" / "m5_ap_by_head.png"
RUNS = {  # run -> legend label, in the order drawn
    "tv-baseline-700": "0.8 m cells (stride 4)",
    "tv-baseline-700-s2": "0.4 m cells (stride 2)",
    "tv-baseline-700-split": "split: 0.4 m small classes, 0.8 m vehicles",
}
# Reference categorical palette slots 1-3 (validated light-mode order), fixed per run
COLORS = dict(zip(RUNS, ["#2a78d6", "#eb6834", "#1baf7a"]))
INK, MUTED, GRID, SURFACE = "#1f1e1c", "#6b6a64", "#e6e5e0", "#fcfcfb"
NAMES = {c: c.replace("_", " ") for c in CLASSES}


def main() -> Path:
    load_dotenv()
    root = Path(os.environ["DATA_OUT"]) / "detect_runs"
    metrics = {r: json.loads((root / r / "metrics.json").read_text())
               for r in RUNS if (root / r / "metrics.json").is_file()}
    first = next(iter(metrics.values()))
    classes = sorted(CLASSES, key=lambda c: first["AP"][c])  # weakest at the bottom
    n = len(metrics)
    h = 0.8 / n
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for k, (run, m) in enumerate(metrics.items()):
        ys = [i + (n - 1 - 2 * k) * h / 2 for i in range(len(classes))]
        ax.barh(ys, [m["AP"][c] for c in classes], height=h, color=COLORS[run],
                edgecolor=SURFACE, linewidth=1.5,
                label=f"{RUNS[run]}  (mAP {m['mAP']:.3f}, NDS {m['NDS']:.3f})")
    ax.set_yticks(range(len(classes)), [NAMES[c] for c in classes])
    ax.set_xlim(0, 1)
    ax.set_xlabel("AP on nuScenes val (150 scenes)", color=MUTED)
    ax.set_title("Pillar detector, 700 train scenes: what the heatmap cell size buys, per class",
                 loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    for label in ax.get_yticklabels():
        label.set_color(INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")  # bars' order
    fig.text(0.01, 0.01, "Same data, schedule (20 epochs) and seed; only the output stride "
             "of the heads differs. Per-class intervals: docs/results/m5_*.md.",
             color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT, facecolor=SURFACE)
    print(OUT)
    return OUT


if __name__ == "__main__":
    main()
