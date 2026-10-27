"""Run a benchmark suite: every config in a fresh process, optionally from a cold page cache.

    uv run python -m bench.run smoke
    uv run python -m bench.run workers --repeats 3 --cache cold

Results are appended to bench/results/<suite>-<cache>-<timestamp>.jsonl, one line per
run, with the environment (VM memory, /dev/shm, git commit) recorded in every line.

Cold cache drops the Linux page cache before each run, so reads really come from disk.
That needs root: `sudo -n` must work for exactly this command. Allow it once with a
sudoers rule (see docs/SETUP.md, "Commands you'll need later"). Without it, cold runs
stop instead of silently measuring a warm cache. Each result's disk_read_gb shows
whether the run actually read from disk.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from bench.suites import SUITES

RESULTS = Path(__file__).parent / "results"
# A root-owned one-purpose script, allowed without a password by a sudoers rule
# (docs/SETUP.md). Narrower than allowing `sh -c ...`, which would allow anything.
DROP_CACHES = ["sudo", "-n", "/usr/local/sbin/drop-caches"]


def drop_caches() -> None:
    r = subprocess.run(DROP_CACHES, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        sys.exit("cold cache needs passwordless sudo for drop_caches "
                 f"(docs/SETUP.md): {r.stderr.strip()}")


def run_one(cfg: dict, timeout_s: int) -> dict:
    try:
        r = subprocess.run([sys.executable, "-m", "bench.harness", json.dumps(cfg)],
                           capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"config": cfg, "error": f"timeout after {timeout_s}s"}
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode != 0 or not lines:
        return {"config": cfg, "error": (r.stderr or r.stdout).strip().splitlines()[-5:]}
    return json.loads(lines[-1])


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--cache", choices=["warm", "cold"], default="warm")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per run")
    a = ap.parse_args(argv)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{a.suite}-{a.cache}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    configs = [{**c, "cache": a.cache} for c in SUITES[a.suite]]
    total = len(configs) * a.repeats
    for rep in range(a.repeats):
        warmed = None
        for i, cfg in enumerate(configs):
            if a.cache == "cold":
                drop_caches()
            elif cfg["reader"] != warmed and a.suite != "smoke":  # smoke: plumbing only
                # Untimed fetch-only pass right before this reader's configs, so "warm" means
                # its files are in the page cache (if they fit: see fits_in_page_cache)
                run_one({"reader": cfg["reader"], "num_workers": 4, "n_batches": 100_000,
                         "step_ms": 0, "warmup_batches": 0, "shuffle": False,
                         "decode": False}, a.timeout)
                warmed = cfg["reader"]
            res = run_one(cfg, a.timeout) | {"repeat": rep}
            with out.open("a") as f:
                f.write(json.dumps(res) + "\n")
            n = rep * len(configs) + i + 1
            summary = res.get("error") or res.get("skipped") or (
                f"{res['samples_per_s']:.0f} samples/s, GPU idle {res['data_wait_fraction']:.0%}")
            print(f"[{n}/{total}] {cfg['reader']:<15} "
                  f"{ {k: v for k, v in cfg.items() if k not in ('reader', 'cache')} } -> {summary}",
                  flush=True)
    print(f"results: {out}")
    return out


if __name__ == "__main__":
    main()
