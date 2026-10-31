"""Check an extracted nuScenes trainval against its own metadata.

    uv run python scripts/check_trainval.py ~/data/nuscenes-trainval

Every file sample_data.json lists under samples/ (keyframes, all sensors) and
sweeps/LIDAR_TOP must exist with a non-zero size. Camera and radar sweeps are deliberately
not extracted (scripts/extract_trainval.sh), so they're counted but not expected.
"""

import json
import sys
from collections import Counter
from pathlib import Path


def expected(path: str) -> bool:
    return path.startswith(("samples/", "sweeps/LIDAR_TOP/"))


def main(root: Path) -> int:
    rows = json.loads((root / "v1.0-trainval" / "sample_data.json").read_text())
    want = [r["filename"] for r in rows if expected(r["filename"])]
    missing = [f for f in want if not (root / f).is_file() or (root / f).stat().st_size == 0]
    by_dir = Counter("/".join(f.split("/")[:2]) for f in want)
    print(f"{len(rows):,} sample_data rows; {len(want):,} expected on disk, "
          f"{len(rows) - len(want):,} skipped on purpose (camera/radar sweeps)")
    for d, n in sorted(by_dir.items()):
        print(f"  {d}: {n:,}")
    if missing:
        print(f"MISSING {len(missing):,} files, e.g. {missing[:3]}")
        return 1
    print("all expected files present")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).expanduser()))
