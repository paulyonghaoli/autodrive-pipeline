"""Run a benchmark suite: every config in a fresh process, optionally from a cold page cache.

    uv run python -m bench.run smoke
    uv run python -m bench.run workers --repeats 3 --cache cold

Results are appended to bench/results/<suite>-<cache>-<timestamp>.jsonl, one line per
run, with the environment (VM memory, /dev/shm, git commit) recorded in every line.

Cold (the default, and the primary measurement) means reads really come from the disk.
Under WSL2 there are two caches in front of it:
  1. Linux's page cache inside the VM: emptied by drop_caches (needs root: `sudo -n` must
     work for the drop-caches script, see docs/SETUP.md);
  2. Windows' cache of the VM's virtual disk file, which drop_caches can't touch. A drop
     alone still served the first ~2.5 GB at 1.6-2.1 GB/s from Windows' memory.
So before each cold run: drop, stream ~FLUSH_GB of *other* data through (evicting the
target's blocks from Windows' cache), drop again. ~30-60 s per run. Each result records
disk MB/s, so a run that hit a cache anyway is visible (GB/s = cache, not disk).

Warm is kept for completeness but isn't reliable on this host: the same data is cached
twice (VM + Windows) in 15.7 GB, and Windows pages the VM's memory out under pressure.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

from bench.suites import DEFAULT_VARIANT, SUITES

load_dotenv()
RESULTS = Path(__file__).parent / "results"
FLUSH_GB = 8  # > what Windows can cache next to an 8 GB VM on a 15.7 GB machine
# A root-owned one-purpose script, allowed without a password by a sudoers rule
# (docs/SETUP.md). Narrower than allowing `sh -c ...`, which would allow anything.
DROP_CACHES = ["sudo", "-n", "/usr/local/sbin/drop-caches"]


def drop_caches() -> None:
    r = subprocess.run(DROP_CACHES, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        sys.exit("cold cache needs passwordless sudo for drop_caches "
                 f"(docs/SETUP.md): {r.stderr.strip()}")


def cold_reset(cfg: dict) -> dict:
    """Empty both caches for this config's files. Returns what the flush did."""
    out = Path(os.environ["DATA_OUT"])
    version = (out / "samples" / "latest").resolve().name
    target = out / "formats" / version / (cfg.get("variant") or DEFAULT_VARIANT[cfg["reader"]])
    others = sorted(f for d in (out / "formats" / version).iterdir() if d.is_dir() and d != target
                    for f in d.rglob("*") if f.is_file())
    drop_caches()
    t0, nbytes = time.perf_counter(), 0
    for f in others:  # stream unrelated files until Windows' cache has turned over
        with open(f, "rb", buffering=0) as fh:
            while chunk := fh.read(8 << 20):
                nbytes += len(chunk)
        if nbytes >= FLUSH_GB << 30:
            break
    drop_caches()  # and drop the flush data itself from Linux's cache
    return {"cold_flush_gb": nbytes / 2**30, "cold_flush_s": time.perf_counter() - t0}


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:  # the whole group already exited
        pass


def run_isolated(cmd: list[str], timeout_s: float) -> tuple[int, str, str] | None:
    """Run cmd in its own process group; None on timeout. The whole group is killed either
    way: killing only the harness orphans its DataLoader workers (and Lance's forkserver),
    which keep reading and holding memory through the next run's flush.

    Output goes to temp files, not pipes: workers inherit the pipes, so communicate() would
    wait for a leaked worker to exit and report a finished run as a timeout."""
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err, text=True, start_new_session=True)
        try:
            p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None
        finally:
            _kill_group(p.pid)  # on timeout, and anything a finished harness leaked
            p.wait()
        out.seek(0)
        err.seek(0)
        return p.returncode, out.read(), err.read()


def run_one(cfg: dict, timeout_s: int) -> dict:
    r = run_isolated([sys.executable, "-m", "bench.harness", json.dumps(cfg)], timeout_s)
    if r is None:
        return {"config": cfg, "error": f"timeout after {timeout_s}s"}
    returncode, stdout, stderr = r
    lines = [ln for ln in stdout.splitlines() if ln.startswith("{")]
    if returncode != 0 or not lines:
        return {"config": cfg, "error": (stderr or stdout).strip().splitlines()[-5:]}
    return json.loads(lines[-1])


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--cache", choices=["warm", "cold"], default="cold")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per run")
    a = ap.parse_args(argv)
    load_dotenv()

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{a.suite}-{a.cache}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    configs = [{**c, "cache": a.cache} for c in SUITES[a.suite]]
    total = len(configs) * a.repeats
    for rep in range(a.repeats):
        warmed = None
        for i, cfg in enumerate(configs):
            flush = {}
            if a.cache == "cold" and a.suite != "smoke":
                flush = cold_reset(cfg)
            elif a.cache == "cold":
                drop_caches()  # smoke: plumbing only, skip the slow flush
            elif cfg["reader"] != warmed and a.suite != "smoke":  # smoke: plumbing only
                # Untimed fetch-only pass right before this reader's configs, so "warm" means
                # its files are in the page cache (if they fit: see fits_in_page_cache)
                run_one({"reader": cfg["reader"], "num_workers": 4, "n_batches": 100_000,
                         "step_ms": 0, "warmup_batches": 0, "shuffle": False,
                         "decode": False}, a.timeout)
                warmed = cfg["reader"]
            res = run_one(cfg, a.timeout) | {"repeat": rep} | flush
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
