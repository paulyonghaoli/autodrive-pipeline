"""Copy written format variants to the local S3 store, for the benchmark's storage axis.

    uv run python -m formats.upload parquet-zstd wds lance

Uploads formats/<version>/<variant>/** to s3://<bucket>/<version>/<variant>/**, same
relative paths (Lance's data/, _versions/ and _transactions/ included). Idempotent: a key
that already has the file's size is skipped. Needs `make s3-up`.
"""

import argparse
import os
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from dotenv import load_dotenv

from formats.common import latest_version_dir, s3_settings


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    a = ap.parse_args(argv)
    load_dotenv()
    s = s3_settings()
    s3 = boto3.client("s3", endpoint_url=s["endpoint"], aws_access_key_id=s["key"],
                      aws_secret_access_key=s["secret"])
    version = latest_version_dir().name
    formats = Path(os.environ["DATA_OUT"]) / "formats" / version
    cfg = TransferConfig(multipart_chunksize=64 << 20, max_concurrency=8)
    for variant in a.variants:
        root = formats / variant
        if not (root / "format_manifest.json").exists():
            raise SystemExit(f"{root}: not a written format variant")
        files = sorted(p for p in root.rglob("*") if p.is_file())
        total = sum(p.stat().st_size for p in files)
        done = 0
        for p in files:
            key = f"{version}/{variant}/{p.relative_to(root).as_posix()}"
            try:
                skip = s3.head_object(Bucket=s["bucket"], Key=key)["ContentLength"] == p.stat().st_size
            except s3.exceptions.ClientError:
                skip = False
            if not skip:
                s3.upload_file(str(p), s["bucket"], key, Config=cfg)
            done += p.stat().st_size
        print(f"{variant}: {len(files)} files, {total / 2**30:.2f} GB -> "
              f"s3://{s['bucket']}/{version}/{variant}/ ({done / 2**30:.2f} GB checked)")


if __name__ == "__main__":
    main()
