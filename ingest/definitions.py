"""Dagster entry point.

Lineage: nuScenes JSON → dlt → raw.* (one asset per table) → dbt staging views + tests.
dagster-dbt maps the dbt source `raw.<table>` to asset key ["raw", <table>], so the
asset keys below are what connect the two halves of the graph.
"""

from pathlib import Path

import duckdb
from dagster import AssetExecutionContext, AssetSpec, Definitions, MaterializeResult, multi_asset
from dagster_dbt import DbtCliResource, DbtProject, dbt_assets

from ingest import metadata

DBT_DIR = Path(__file__).parent / "dbt"
dbt_project = DbtProject(project_dir=DBT_DIR, profiles_dir=DBT_DIR)
dbt_project.prepare_if_dev()  # runs `dbt parse` under `dagster dev`; `make dbt-parse` otherwise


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


@dbt_assets(manifest=dbt_project.manifest_path)
def nuscenes_dbt(context: AssetExecutionContext, dbt: DbtCliResource):
    yield from dbt.cli(["build"], context=context).stream()


defs = Definitions(
    assets=[nuscenes_raw, nuscenes_dbt],
    resources={"dbt": DbtCliResource(project_dir=dbt_project)},
)
