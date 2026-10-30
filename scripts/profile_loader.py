"""Where does a loader config spend its CPU? py-spy over the harness and its workers.

    uv run python scripts/profile_loader.py '{"reader": "wds", "variant": "wds-x16"}'

Runs one bench.harness config under `py-spy record --subprocesses` (sampling children
needs no root, unlike attaching), then buckets every sampled stack by the innermost frame
that matches a known kind of work, separately for the main process and the workers.
Prints a Markdown table; the raw collapsed stacks go to $DATA_OUT/profiles/ (large, not
committed). Run it on a quiet machine with a warm or cold cache as you need; it doesn't
reset caches itself.
"""

import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

# Matched against the whole stack, in this order; the first that matches wins
BUCKETS = [
    ("JPEG decode (PIL)", r"PIL/|ImageFile|Image\.py|\bconvert \("),
    ("JPEG decode (torchvision)", r"torchvision/io|decode_jpeg"),
    ("batch to shared memory", (r"multiprocessing/reductions|share_memory|_share_filename|"
                                r"reduce_storage|rebuild_storage|_new_shared")),
    ("collate (stack)", r"\bcollate\b|torch/utils/data/_utils/collate"),
    ("numpy copy / stack", r"numpy/|\bnp\.|_points|\bstack \("),
    ("Parquet read", r"pyarrow/parquet|read_row_group|to_pylist"),
    ("Lance read", r"lance/"),
    ("tar / WebDataset", r"tarfile|webdataset/"),
    ("pickle / queue", r"multiprocessing/(queues|connection|reduction|resource_sharer)|pickle"),
    ("pinning batches (pin_memory thread)", r"pin_memory"),
    ("simulated GPU step", r"__call__ \(bench/harness\.py|_sleep"),
    ("H2D copy", r"\.to \(|torch/cuda/__init__\.py"),  # after the step: both synchronize
    ("harness's own sampling (psutil)", r"psutil/"),
]


def bucket(stack: str) -> str:
    return next((name for name, pat in BUCKETS if re.search(pat, stack)), "other")


def main(argv=None) -> None:
    load_dotenv()
    cfg = json.loads((argv or sys.argv[1:])[0])
    out_dir = Path(os.environ["DATA_OUT"]) / "profiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / f"pyspy-{cfg.get('reader')}-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    harness = subprocess.run(
        ["py-spy", "record", "--subprocesses", "--rate", "200", "--format", "raw",
         "--output", str(raw), "--", sys.executable, "-m", "bench.harness", json.dumps(cfg)],
        capture_output=True, text=True, check=True)
    result = json.loads([ln for ln in harness.stdout.splitlines() if ln.startswith("{")][-1])

    # raw lines: 'process <pid>:"<cmd>";[process <pid>:"<cmd>";]frame;...;frame <count>'.
    # The chain starts at the harness (py-spy launched it); a worker adds one level.
    per_proc: dict[str, Counter] = defaultdict(Counter)
    main_pid = None
    for line in raw.read_text().splitlines():
        stack, _, count = line.rpartition(" ")
        parts = stack.split(";")  # a command line never contains ";"
        pids = [m.group(1) for p in parts if (m := re.match(r"process (\d+):", p))]
        if not pids:
            continue
        main_pid = pids[0]
        frames = ";".join(p for p in parts if not p.startswith("process "))
        per_proc[pids[-1]][bucket(frames)] += int(count)
    main = per_proc.pop(main_pid, Counter())
    workers = sum(per_proc.values(), Counter())

    print(f"Config: `{json.dumps(cfg)}`  ")
    print(f"Run: {result['samples_per_s']:.0f} samples/s, GPU idle "
          f"{result['data_wait_fraction']:.0%}, {len(per_proc)} worker process(es). "
          f"Raw stacks: `{raw}`\n")
    print("| Work | workers' share | main process' share |\n|---|---|---|")
    wt, mt = sum(workers.values()) or 1, sum(main.values()) or 1
    for name in [b for b, _ in BUCKETS] + ["other"]:
        if workers[name] or main[name]:
            print(f"| {name} | {workers[name] / wt:.0%} | {main[name] / mt:.0%} |")


if __name__ == "__main__":
    main()
