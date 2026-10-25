"""Write a published samples version into one benchmark format.

    uv run python -m formats.write parquet --compression zstd
    uv run python -m formats.write wds
    uv run python -m formats.write lance

Output: $DATA_OUT/formats/<dataset_version>/<format>[-<variant>]/ plus format_manifest.json.
Idempotent (an existing manifest means done), and written via <name>.partial → rename like
the samples, so a crashed write is never benchmarked. A CLI, not a Dagster asset: format
variants are short-lived experiments, not pipeline products.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

from formats import lance_fmt, parquet_fmt, wds_fmt
from formats.common import iter_records, latest_version_dir


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main(argv=None) -> dict:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("format", choices=["parquet", "wds", "lance"])
    ap.add_argument("--compression", default="zstd", help="parquet only: zstd | snappy | none")
    ap.add_argument("--limit", type=int, help="first N samples only (smoke tests)")
    ap.add_argument("--replicas", type=int, default=1)
    ap.add_argument("--out", type=Path, help="override the output directory")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    version_dir = latest_version_dir()
    variant = a.format + (f"-{a.compression}" if a.format == "parquet" else "") \
        + (f"-x{a.replicas}" if a.replicas > 1 else "") + (f"-n{a.limit}" if a.limit else "")
    out = a.out or Path(os.environ["DATA_OUT"]) / "formats" / version_dir.name / variant
    if (out / "format_manifest.json").exists() and not a.force:
        print(f"exists: {out}")
        return json.loads((out / "format_manifest.json").read_text())

    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    records = iter_records(version_dir, limit=a.limit, replicas=a.replicas)
    if a.format == "parquet":
        stats = parquet_fmt.write(records, partial, compression=a.compression)
    elif a.format == "wds":
        stats = wds_fmt.write(records, partial)
    else:
        stats = lance_fmt.write(records, partial)

    nbytes = dir_bytes(partial)
    manifest = {"format": a.format, "variant": variant, "dataset_version": version_dir.name,
                "replicas": a.replicas, "limit": a.limit, "bytes": nbytes,
                "write_mb_per_s": nbytes / 1e6 / stats["seconds"], **stats}
    (partial / "format_manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    os.replace(partial, out)
    print(json.dumps(manifest))
    return manifest


if __name__ == "__main__":
    main()
