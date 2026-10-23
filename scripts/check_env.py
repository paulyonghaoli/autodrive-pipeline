"""M0 done-check. Run with `make check`; every line should say OK."""

import os
import platform
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
failed = False


def report(name: str, ok: bool, detail: str) -> None:
    global failed
    failed |= not ok
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")


# Platform: benchmarks must run on Linux (WSL2), not native Windows
is_linux = platform.system() == "Linux"
report("platform", is_linux, f"{platform.system()} {platform.release()}"
       + ("" if is_linux else " (run benchmarks in WSL2)"))

cwd = Path.cwd().resolve()
on_windows_mount = str(cwd).startswith("/mnt/")
report("repo location", not on_windows_mount,
       str(cwd) + (" (on /mnt/c: slow I/O, clone into ~/)" if on_windows_mount else ""))

# CUDA
try:
    import torch

    cuda = torch.cuda.is_available()
    detail = f"torch {torch.__version__}, " + (
        f"{torch.cuda.get_device_name(0)}" if cuda else "CUDA not available"
    )
    report("cuda", cuda, detail)
except ImportError as e:
    report("cuda", False, f"torch not installed ({e})")

# Dataset
root = Path(os.environ.get("NUSCENES_ROOT", ""))
version = os.environ.get("NUSCENES_VERSION", "v1.0-mini")
meta = root / version
expected = ["scene.json", "sample.json", "sample_data.json", "calibrated_sensor.json",
            "ego_pose.json", "sensor.json", "sample_annotation.json"]
missing = [f for f in expected if not (meta / f).exists()]
report("nuscenes metadata", bool(os.environ.get("NUSCENES_ROOT")) and not missing,
       f"{meta}" + (f" missing {missing}" if missing else ""))
for sub in ["samples", "sweeps"]:
    report(f"nuscenes {sub}/", (root / sub).is_dir(), str(root / sub))

# Local S3 (SeaweedFS)
try:
    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL", "http://localhost:8333"),
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY"),
        aws_secret_access_key=os.environ.get("S3_SECRET_KEY"),
    )
    bucket = os.environ.get("S3_BUCKET", "autodrive")
    s3.head_bucket(Bucket=bucket)
    report("s3", True, f"bucket '{bucket}' reachable")
except ImportError:
    report("s3", False, "boto3 not installed (uv sync --all-groups)")
except Exception as e:  # noqa: BLE001 -- connection refused, auth, missing bucket: all mean FAIL
    report("s3", False, f"{type(e).__name__}: {e} (make s3-up)")

sys.exit(1 if failed else 0)
