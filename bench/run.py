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
So before each cold run: drop, stream FLUSH_GB of a dedicated filler file through (evicting
the target's blocks from Windows' cache), drop again. Each result records disk MB/s.

FLUSH_GB must exceed what Windows can cache beside the VM (host RAM - VM memory). On the
first laptop (8 GB VM, 15.7 GB host) cache hits read at 1.6-2.1 GB/s against a few hundred
MB/s from disk, so they showed in disk MB/s. On the current one (32 GB VM, 64 GB host, NVMe
at ~8 GB/s) scripts/calibrate_flush.py measured the same ~8 GB/s with or without a flush, so
disk MB/s can no longer tell cache from disk. The flush is sized to make Windows' cache
irrelevant instead: 48 GB > the ~32 GB Windows has left, and it costs ~7 s at 8 GB/s.

Warm is kept for completeness but wasn't reliable on the first laptop: the same data was
cached twice (VM + Windows) in 15.7 GB, and Windows paged the VM's memory out under pressure.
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
FLUSH_GB = 48  # > what Windows can cache beside a 32 GB VM on a 64 GB host (see above)
CHUNK = 8 << 20
# A root-owned one-purpose script, allowed without a password by a sudoers rule
# (docs/SETUP.md). Narrower than allowing `sh -c ...`, which would allow anything.
DROP_CACHES = ["sudo", "-n", "/usr/local/sbin/drop-caches"]


def drop_caches() -> None:
    r = subprocess.run(DROP_CACHES, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        sys.exit("cold cache needs passwordless sudo for drop_caches "
                 f"(docs/SETUP.md): {r.stderr.strip()}")


def filler_path() -> Path:
    return Path(os.environ["DATA_OUT"]) / "flush" / "filler.bin"


def ensure_file(path: Path, gb: float) -> None:
    """Create path with at least gb GB of incompressible bytes, unless it already has them."""
    want = int(gb * 2**30)
    if path.exists() and path.stat().st_size >= want:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    block = os.urandom(CHUNK)  # repeated, but distinct from anything else on disk
    print(f"writing {gb:.0f} GB to {path} ...", flush=True)
    with open(path, "wb") as f:
        f.writelines(block for _ in range(want // CHUNK))
        os.fsync(f.fileno())


def read_file(path: Path, limit: int | None = None) -> tuple[int, float]:
    """Read up to limit bytes unbuffered; returns (bytes, seconds)."""
    t0, n = time.perf_counter(), 0
    with open(path, "rb", buffering=0) as f:
        while (limit is None or n < limit) and (chunk := f.read(CHUNK)):
            n += len(chunk)
    return n, time.perf_counter() - t0


def cold_reset() -> dict:
    """Empty both caches. Returns what the flush did."""
    ensure_file(filler_path(), FLUSH_GB)
    drop_caches()
    nbytes, seconds = read_file(filler_path(), FLUSH_GB << 30)  # turn Windows' cache over
    drop_caches()  # and drop the flush data itself from Linux's cache
    return {"cold_flush_gb": nbytes / 2**30, "cold_flush_s": seconds}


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
    ap.add_argument("--replicas", type=int, default=1,
                    help="read the -x<N> variants written by `formats.write --replicas N`")
    a = ap.parse_args(argv)
    load_dotenv()

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{a.suite}-{a.cache}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    configs = [{**c, "cache": a.cache} for c in SUITES[a.suite]]
    if a.replicas > 1:
        configs = [{**c, "variant": (c.get("variant") or DEFAULT_VARIANT[c["reader"]])
                    + f"-x{a.replicas}"} for c in configs]
    total = len(configs) * a.repeats
    for rep in range(a.repeats):
        warmed = None
        for i, cfg in enumerate(configs):
            flush = {}
            if a.cache == "cold" and a.suite != "smoke":
                flush = cold_reset()
            elif a.cache == "cold":
                drop_caches()  # smoke: plumbing only, skip the slow flush
            elif cfg["reader"] != warmed and a.suite != "smoke":  # smoke: plumbing only
                # Untimed fetch-only pass right before this reader's configs, so "warm" means
                # its files are in the page cache (if they fit: see fits_in_page_cache)
                run_one({"reader": cfg["reader"], "variant": cfg.get("variant"), "num_workers": 4, "n_batches": 100_000,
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
