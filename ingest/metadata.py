"""dlt pipeline: nuScenes JSON metadata tables → DuckDB `raw` schema.

Design choices:
- One dlt resource per JSON file, `replace` disposition: the source is a static
  snapshot, so a full reload is simpler and cheaper than merge logic.
- `max_table_nesting=0`: nested lists (translation, rotation, camera_intrinsic,
  attribute_tokens) stay as JSON columns instead of dlt's default child tables.
  A 3-vector split into a child table with one row per element is unusable;
  parsing happens once, explicitly, in the dbt staging layer.
- Rows are yielded per file, not materialized as one list across files. For
  trainval (sample_data.json is >1 GB) swap json.load for a streaming parser.
"""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import dlt
from dotenv import load_dotenv

load_dotenv()

# Tables the pipeline expects; the Dagster asset declares one output per table
TABLES = [
    "attribute", "calibrated_sensor", "category", "ego_pose", "instance", "log", "map",
    "sample", "sample_annotation", "sample_data", "scene", "sensor", "visibility",
]


def metadata_dir() -> Path:
    root = Path(os.environ["NUSCENES_ROOT"])
    return root / os.environ.get("NUSCENES_VERSION", "v1.0-mini")


def duckdb_path() -> Path:
    return Path(os.environ.get("DUCKDB_PATH")
                or Path(os.environ["DATA_OUT"]) / "autodrive.duckdb")


def _rows(path: Path) -> Iterator[dict]:
    yield from json.loads(path.read_text())


@dlt.source(name="nuscenes", max_table_nesting=0)
def nuscenes_metadata(meta_dir: Path):
    for table in TABLES:
        yield dlt.resource(
            _rows(meta_dir / f"{table}.json"),
            name=table,
            write_disposition="replace",
            primary_key="token",
        )


def run() -> dlt.common.pipeline.LoadInfo:
    db = duckdb_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    pipeline = dlt.pipeline(
        pipeline_name="nuscenes_metadata",
        # Pipeline state per database file: mini and trainval loads must never share it
        pipelines_dir=str(db.parent / ".dlt" / db.stem),
        destination=dlt.destinations.duckdb(str(db)),
        dataset_name="raw",
    )
    return pipeline.run(nuscenes_metadata(metadata_dir()))


if __name__ == "__main__":
    print(run())
