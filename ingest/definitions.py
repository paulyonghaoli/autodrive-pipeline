"""Dagster entry point.

Lineage: nuScenes JSON → dlt → raw.* (one asset per table) → dbt staging + intermediate
→ Python sensor assets (time sync, ...) → the detection index (M3/M5).
dagster-dbt maps the dbt source `raw.<table>` to asset key ["raw", <table>], so the
raw asset keys below are what connect dlt to dbt.
"""

import duckdb
from dagster import (
    AssetExecutionContext,
    AssetSpec,
    Definitions,
    MaterializeResult,
    in_process_executor,
    multi_asset,
)
from dagster_dbt import DbtCliResource

from ingest import metadata
from ingest.dbt_assets import dbt_project, nuscenes_dbt
from ingest.detection_assets import detection_index
from ingest.projection_assets import ego_motion_shift, projection_mosaics
from ingest.samples_assets import dataset_manifest, training_samples
from ingest.sync_assets import sync_report, synced_frames


@multi_asset(
    name="nuscenes_raw",
    specs=[AssetSpec(["raw", t], group_name="raw") for t in metadata.TABLES],
)
def nuscenes_raw(context: AssetExecutionContext):
    """Load all nuScenes metadata tables with dlt. One run, one asset per table."""
    context.log.info(str(metadata.run()))
    with duckdb.connect(str(metadata.duckdb_path()), read_only=True) as con:
        for t in metadata.TABLES:
            rows = con.execute(f'select count(*) from raw."{t}"').fetchone()[0]
            yield MaterializeResult(asset_key=["raw", t], metadata={"rows": rows})


defs = Definitions(
    assets=[nuscenes_raw, nuscenes_dbt, synced_frames, sync_report,
            ego_motion_shift, projection_mosaics, training_samples, dataset_manifest,
            detection_index],
    resources={"dbt": DbtCliResource(project_dir=dbt_project)},
    # DuckDB is one file with a single writer, and even a read-only connection from another
    # process blocks it. Run steps one at a time in one process instead of in parallel
    # subprocesses. Fine at this size; a shared warehouse would lift this.
    executor=in_process_executor,
)
