"""Regenerate the report's figures into docs/report/figures/ (vector PDF).

    uv run python docs/report/make_figures.py

Every number plotted comes from a file already in the repo:
- gpu_util_vs_step.pdf: bench/results/*.jsonl, via bench.plots (the README chart, as PDF).
- ap_by_head.pdf: $DATA_OUT/detect_runs/<run>/metrics.json for detect.plots' runs, drawn
  compact. Needs the
  trainval runs; skipped (the committed PDF is kept) when they aren't on this machine.
- budget_paired.pdf: the paired-difference table in docs/results/m5_budget_experiment.md.
- crowd_recall.pdf: the recall tables in docs/results/m5_stride2.md and m5_split_heads.md.
- tracking_variants.pdf: the "every variant against greedy" table in docs/results/tracking.md.
The report builds from the committed PDFs; this script is only needed to redraw them.
"""

import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "figures"
RESULTS = ROOT / "docs" / "results"
INK, MUTED, GRID = "#1f1e1c", "#6b6a64", "#e6e5e0"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
NUM = re.compile(r"[+−-]?\d+\.\d+")


def nums(cell: str) -> list[float]:
    return [float(x.replace("−", "-")) for x in NUM.findall(cell)]


def table_after(md: str, heading_start: str) -> list[list[str]]:
    """Rows (cells stripped of ** markers) of the first table whose header starts so."""
    lines = md.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(heading_start):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip().replace("**", "") for c in row.strip("|").split("|")])
            return rows
    raise SystemExit(f"table '{heading_start}' not found")


def style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)


def gpu_util():
    import bench.plots as bp
    bp.OUT = OUT / "gpu_util_vs_step.pdf"
    bp.main()


def ap_by_head():
    """detect.plots' chart, redrawn compact for half a page: same runs, same metrics.json."""
    import json

    from dotenv import load_dotenv

    import detect.plots as dp
    load_dotenv(ROOT / ".env")
    runs = Path(os.environ.get("DATA_OUT", "/nonexistent")) / "detect_runs"
    if not all((runs / r / "metrics.json").is_file() for r in dp.RUNS):
        print("ap_by_head: trainval runs not found, keeping the committed PDF")
        return
    m = {r: json.loads((runs / r / "metrics.json").read_text()) for r in dp.RUNS}
    labels = {"tv-baseline-700": "0.8 m cells", "tv-baseline-700-s2": "0.4 m cells",
              "tv-baseline-700-split": "split heads"}
    first = next(iter(m.values()))
    classes = sorted(first["AP"], key=lambda c: first["AP"][c])
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    h = 0.26
    for k, (run, color) in enumerate(zip(dp.RUNS, [BLUE, ORANGE, GREEN])):
        ys = [i + (1 - k) * h for i in range(len(classes))]
        ax.barh(ys, [m[run]["AP"][c] for c in classes], height=h, color=color,
                label=f"{labels[run]} (mAP {m[run]['mAP']:.3f})")
    ax.set_yticks(range(len(classes)), [c.replace("_", " ") for c in classes])
    ax.set_xlim(0, 1)
    ax.set_xlabel("AP on nuScenes val (150 scenes)", color=MUTED, fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "ap_by_head.pdf")
    print(OUT / "ap_by_head.pdf")


def budget_paired():
    rows = table_after((RESULTS / "m5_budget_experiment.md").read_text(),
                       "| AP difference, 2-seed mean")
    comps = [("mined − random", BLUE), ("uncertain − random", ORANGE)]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    labels = [r[0] for r in rows]
    for k, (name, color) in enumerate(comps):
        for i, r in enumerate(rows):
            d, lo, hi = nums(r[1 + k])
            y = i + (0.17 if k == 0 else -0.17)
            ax.plot([100 * lo, 100 * hi], [y, y], color=color, linewidth=2,
                    solid_capstyle="round")
            ax.plot(100 * d, y, "o", color=color, markersize=5,
                    markeredgecolor="white", label=name if i == 0 else None)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("AP difference, points (2-seed mean, 95% paired scene-bootstrap interval)",
                  color=MUTED, fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "budget_paired.pdf")
    print(OUT / "budget_paired.pdf")


def crowd_recall():
    s2 = table_after((RESULTS / "m5_stride2.md").read_text(), "| nearest other pedestrian")
    sp = table_after((RESULTS / "m5_split_heads.md").read_text(), "| recall | stride 4")
    bins = ["< 1 m", "1–2 m", "> 2 m"]
    stride4 = [nums(c)[0] for c in s2[0][1:]]
    stride2 = [nums(c)[0] for c in s2[1][1:]]
    split_lt1 = next(nums(r[3])[0] for r in sp if r[0].startswith("pedestrians within 1 m"))
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    w = 0.26
    xs = range(len(bins))
    ax.bar([x - w for x in xs], stride4, w, color=BLUE, label="0.8 m cells (stride 4)")
    ax.bar(list(xs), stride2, w, color=ORANGE, label="0.4 m cells (stride 2)")
    ax.bar([w], [split_lt1], w, color=GREEN, label="split heads (< 1 m only reported)")
    for x, v in zip([x - w for x in xs], stride4):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    for x, v in zip(xs, stride2):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    ax.text(w, split_lt1 + 0.02, f"{split_lt1:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(list(xs), bins)
    ax.set_ylim(0, 1)
    ax.set_xlabel("distance to the nearest other pedestrian", color=MUTED, fontsize=8)
    ax.set_ylabel("pedestrian recall (score ≥ 0.3)", color=MUTED, fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "crowd_recall.pdf")
    print(OUT / "crowd_recall.pdf")


def tracking_variants():
    rows = table_after((RESULTS / "tracking.md").read_text(), "| tracker | AMOTA | Δ AMOTA vs greedy")
    panels = [("all classes", 2), ("car", 3), ("pedestrian", 4)]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True)
    labels = [r[0].replace(" (pre-declared)", "").replace(" (post-hoc)", "") for r in rows]
    for ax, (title, col) in zip(axes, panels):
        for i, r in enumerate(rows):
            d, lo, hi = nums(r[col])
            color = ORANGE if "post-hoc" in r[0] else BLUE
            ax.plot([100 * lo, 100 * hi], [i, i], color=color, linewidth=2,
                    solid_capstyle="round")
            ax.plot(100 * d, i, "o", color=color, markersize=5, markeredgecolor="white")
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=8, color=INK)
        style(ax)
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].invert_yaxis()
    fig.supxlabel("AMOTA difference from greedy, points (95% paired scene-bootstrap interval)",
                  color=MUTED, fontsize=8)
    handles = [plt.Line2D([], [], marker="o", color=c, linewidth=2, label=t)
               for c, t in ((BLUE, "run as predicted"), (ORANGE, "post-hoc"))]
    fig.legend(handles=handles, frameon=False, fontsize=7, ncol=2, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "tracking_variants.pdf")
    print(OUT / "tracking_variants.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    gpu_util()
    ap_by_head()
    budget_paired()
    crowd_recall()
    tracking_variants()
