"""How much must bench.run stream through to make a read really cold on this machine?

    uv run python scripts/calibrate_flush.py --flush-gb 0 8 16 24 32 48

drop_caches only empties Linux's page cache; Windows also caches the VM's virtual disk file,
and how much it can hold depends on host RAM. For each flush size: warm a target file, drop,
stream that many GB of the filler file bench.run flushes with, drop again, then time a
re-read of the target. The smallest flush after which the re-read stops speeding up is
enough. If the re-read is the same speed at every size (as on the 64 GB laptop: ~8 GB/s),
sequential reads can't tell Windows' cache from the disk; see FLUSH_GB in bench/run.py.
"""

import argparse

from dotenv import load_dotenv

from bench.run import drop_caches, ensure_file, filler_path, read_file


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--flush-gb", type=float, nargs="+", default=[0, 8, 16, 24, 32, 48])
    ap.add_argument("--target-gb", type=float, default=4)
    a = ap.parse_args()

    filler = filler_path()
    target = filler.with_name("target.bin")
    ensure_file(target, a.target_gb)
    ensure_file(filler, max(a.flush_gb))

    print("flush_gb  target_reread_MB/s  flush_MB/s")
    for gb in a.flush_gb:
        read_file(target)  # warm: now in Linux's cache and (likely) Windows'
        drop_caches()
        fn, fs = read_file(filler, int(gb * 2**30)) if gb else (0, 1.0)
        drop_caches()
        n, s = read_file(target)
        print(f"{gb:>8.0f}  {n / 1e6 / s:>18.0f}  {fn / 1e6 / fs if gb else 0:>10.0f}", flush=True)


if __name__ == "__main__":
    main()
