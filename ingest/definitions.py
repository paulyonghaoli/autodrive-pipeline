"""Dagster entry point. M0 has a single asset that proves the dataset is reachable;
M1 replaces it with the dlt → dbt → sensor-asset graph."""

import json
import os
from pathlib import Path

from dagster import AssetExecutionContext, Definitions, MaterializeResult, asset
from dotenv import load_dotenv

load_dotenv()


@asset
def nuscenes_tables(context: AssetExecutionContext) -> MaterializeResult:
    """Row counts of the nuScenes JSON metadata tables."""
    root = Path(os.environ["NUSCENES_ROOT"]) / os.environ.get("NUSCENES_VERSION", "v1.0-mini")
    counts = {p.stem: len(json.loads(p.read_text())) for p in sorted(root.glob("*.json"))}
    context.log.info(counts)
    return MaterializeResult(metadata={name: n for name, n in counts.items()})


defs = Definitions(assets=[nuscenes_tables])
