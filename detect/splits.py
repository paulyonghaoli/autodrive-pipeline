"""The official nuScenes scene splits (detect/splits.json, copied from nuscenes-devkit by
`make devkit-detection-fixtures`), and the keyframes in each."""

import json
from functools import cache
from pathlib import Path


@cache
def scenes(split: str) -> list[str]:
    data = json.loads((Path(__file__).parent / "splits.json").read_text())
    return data["splits"][split]


def keyframes(con, split: str) -> list[str]:
    """Sample tokens of every keyframe in the split's scenes that the database holds,
    in scene then time order."""
    return [t for (t,) in con.execute("""
        select s.sample_token from staging.stg_sample s join staging.stg_scene sc using (scene_token)
        where sc.scene_name in (select unnest(?)) order by sc.scene_name, s.timestamp_us
    """, [scenes(split)]).fetchall()]
