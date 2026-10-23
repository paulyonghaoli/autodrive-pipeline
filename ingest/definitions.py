"""Dagster entry point.

Lineage: nuScenes JSON → dlt → raw.* (one asset per table) → dbt staging + intermediate
→ Python sensor assets (time sync, ...).
dagster-dbt maps the dbt source `raw.<table>` to asset key ["raw", <table>], so the
raw asset keys below are what connect dlt to dbt.
"""

import duckdb
from dagster import AssetExecutionContext, AssetSpec, Definitions, MaterializeResult, multi_asset
from dagster_dbt import DbtCliResource

from ingest import metadata
from ingest.dbt_assets import dbt_project, nuscenes_dbt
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
    assets=[nuscenes_raw, nuscenes_dbt, synced_frames, sync_report],
    resources={"dbt": DbtCliResource(project_dir=dbt_project)},
)
