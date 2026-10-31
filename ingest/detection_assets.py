"""M3: the detection index (detect.index) as a Dagster asset, downstream of the dbt models.

One file for the whole dataset, not partitioned: it builds in seconds on mini and is one
pass over two DuckDB tables on trainval. Points aren't copied (docs/PLAN.md, M3 step 5).
"""

import duckdb
import pyarrow.parquet as pq
from dagster import AssetExecutionContext, MaterializeResult, asset
from dagster_dbt import get_asset_key_for_model

from detect.index import build, index_path
from ingest.dbt_assets import nuscenes_dbt
from ingest.metadata import duckdb_path


@asset(
    deps=[get_asset_key_for_model([nuscenes_dbt], m)
          for m in ("int_sensor_frames", "int_keyframe_boxes")],
    group_name="detection",
)
def detection_index(context: AssetExecutionContext) -> MaterializeResult:
    """$DATA_OUT/detection/<db>/index.parquet: keyframes, sweep transforms, ego-frame boxes."""
    with duckdb.connect(str(duckdb_path()), read_only=True) as con:
        table = build(con)
    out = index_path(str(duckdb_path()))
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")
    labels = table.column("labels").to_pylist()
    return MaterializeResult(metadata={
        "path": str(out), "keyframes": table.num_rows,
        "boxes": sum(len(x) for x in labels),
        "keyframes_without_full_sweeps": sum(len(p) < 10 for p in table.column("lidar_paths").to_pylist()),
    })
