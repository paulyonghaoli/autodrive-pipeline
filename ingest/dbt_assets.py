"""dbt project as Dagster assets. Separate module so Python assets can depend on dbt models
via get_asset_key_for_model without importing definitions.py."""

from pathlib import Path

from dagster import AssetExecutionContext
from dagster_dbt import DbtCliResource, DbtProject, dbt_assets

DBT_DIR = Path(__file__).parent / "dbt"
dbt_project = DbtProject(project_dir=DBT_DIR, profiles_dir=DBT_DIR)
dbt_project.prepare_if_dev()  # runs `dbt parse` under `dagster dev`; `make dbt-parse` otherwise


@dbt_assets(manifest=dbt_project.manifest_path)
def nuscenes_dbt(context: AssetExecutionContext, dbt: DbtCliResource):
    yield from dbt.cli(["build"], context=context).stream()
