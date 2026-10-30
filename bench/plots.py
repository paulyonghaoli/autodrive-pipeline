"""M2's one chart: GPU utilization vs model step time, per format, before and after the fix.

    uv run python -m bench.plots

GPU utilization = share of wall time the GPU spends on the (simulated) model step:
1 - data wait - H2D - exposed GPU decode. Solid: PIL decode in the workers, as shipped.
Dashed: nvJPEG on the GPU, overlapped with the step. Medians over repeats, x16, cold.
Writes docs/results/m2_gpu_util_vs_step.png.
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
OUT = Path(__file__).parents[1] / "docs" / "results" / "m2_gpu_util_vs_step.png"
SOURCES = {  # the suites the chart is drawn from: change these when a suite is rerun
    "pil": ["step-cold-20261029-220152.jsonl"],
    "nvjpeg": ["overlap-cold-20261030-180708.jsonl", "fixed_step-cold-LATEST"],
}
READERS = ["parquet_map", "parquet_stream", "wds", "lance"]
NAMES = {"parquet_map": "Parquet (random access)", "parquet_stream": "Parquet (streaming)",
         "wds": "WebDataset", "lance": "Lance"}
# Reference categorical palette slots 1-4 (validated light-mode order), fixed per reader
COLORS = dict(zip(READERS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
INK, MUTED, GRID, SURFACE = "#1f1e1c", "#6b6a64", "#e6e5e0", "#fcfcfb"


def _files(names: list[str]) -> list[Path]:
    out = []
    for n in names:
        if n.endswith("-LATEST"):  # newest run of that suite
            found = sorted(RESULTS.glob(n.removesuffix("-LATEST") + "-*.jsonl"))
            out += found[-1:]
        else:
            out.append(RESULTS / n)
    return out


def series(kind: str) -> dict[str, list[tuple[float, float]]]:
    cells = defaultdict(list)
    for f in _files(SOURCES[kind]):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            c = r["config"]
            if "error" in r or "skipped" in r:
                continue
            if kind == "nvjpeg" and not (c.get("decoder") == "nvjpeg" and c.get("overlap_decode")):
                continue
            cells[(c["reader"], c["step_ms"])].append(r["gpu_busy_fraction"])
    out = defaultdict(list)
    for (reader, step), vals in sorted(cells.items(), key=lambda kv: kv[0][1]):
        out[reader].append((step, statistics.median(vals)))
    return out


def main() -> Path:
    steps = [0.0, 10.0, 50.0, 200.0]
    x = {s: i for i, s in enumerate(steps)}  # evenly spaced: the steps span 0 to 200 ms
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for kind, style, marker in [("pil", "-", "o"), ("nvjpeg", "--", "s")]:
        for reader, pts in series(kind).items():
            pts = [(s, v) for s, v in pts if s in x]
            ax.plot([x[s] for s, _ in pts], [v for _, v in pts], linestyle=style, marker=marker,
                    markersize=6, linewidth=2, color=COLORS[reader], solid_capstyle="round",
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_xticks(range(len(steps)), [f"{s:.0f} ms" for s in steps])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Simulated model step per batch of 8", color=MUTED)
    ax.set_ylabel("GPU utilization (share of wall time on the step)", color=MUTED)
    ax.set_title("Six full-resolution cameras: decode on the GPU, or the GPU waits",
                 loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    # Two legends: color = format, line style = where the JPEGs are decoded
    from matplotlib.lines import Line2D
    fmt = ax.legend([Line2D([], [], color=COLORS[r], linewidth=3) for r in READERS],
                    [NAMES[r] for r in READERS], title="Format", frameon=False, fontsize=8,
                    title_fontsize=8, labelcolor=INK, loc="upper left")
    fmt.get_title().set_color(MUTED)
    ax.add_artist(fmt)
    sty = ax.legend([Line2D([], [], color=INK, linewidth=2, marker="o", markersize=5),
                     Line2D([], [], color=INK, linewidth=2, linestyle="--", marker="s", markersize=5)],
                    ["PIL in the workers", "nvJPEG on the GPU, overlapped"], title="Decode",
                    frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK, handlelength=3,
                    loc="upper left", bbox_to_anchor=(0, 0.72))
    sty.get_title().set_color(MUTED)
    ax.text(2.06, 0.35, "the three streaming formats overlap", color=MUTED, fontsize=7)
    fig.text(0.01, 0.01, "nuScenes-mini replicated x16, cold cache, median of 3 runs. "
             "RTX 5090 Laptop, 32 GB WSL2 VM.", color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT, facecolor=SURFACE)
    print(OUT)
    return OUT


if __name__ == "__main__":
    main()
