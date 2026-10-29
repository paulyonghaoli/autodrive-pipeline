"""Time sync: match every reference-sensor sweep (LIDAR_TOP) to one frame of every other
channel in the same scene, then report how well the streams line up.

Design choices:
- Triggered vs free-running sensors. nuScenes cameras are fired by the spinning lidar, so
  each camera sits at a fixed latency from the lidar timestamp (CAM_FRONT ≈ -35 ms, ~1 ms
  spread). Nearest-in-time is the wrong rule for them: it often grabs the *next* exposure,
  which belongs to a different sweep. So each channel's trigger offset is estimated from
  nuScenes keyframe pairs, and matching targets t_lidar + offset. Radars free-run (offset
  spread over their whole period), so for them offset = 0 and nearest-in-time is the rule.
- Store the chosen frame, raw dt and residual (dt - offset) even beyond tolerance, plus a
  `within_tolerance` flag. Tolerance becomes a query-time choice: the report sweeps it
  without re-matching.
- Match per scene. Timestamps across scenes are never compared.
- The matching math lives in autodrive.sync (pure, unit-tested); this file is only I/O.
"""

from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
from dagster import AssetExecutionContext, Config, MaterializeResult, MetadataValue, asset
from dagster_dbt import get_asset_key_for_model

from autodrive.sync import match_nearest, trigger_offset_us
from ingest.dbt_assets import nuscenes_dbt
from ingest.metadata import duckdb_path

# Frames further than this from the target time are recorded as having no neighbour
SEARCH_CAP_US = 500_000
TOLERANCE_GRID_MS = [2, 5, 10, 20, 30, 40, 50, 100]
REPORT_PATH = Path(__file__).parents[1] / "docs" / "results" / "m1_sync.md"


class SyncConfig(Config):
    ref_channel: str = "LIDAR_TOP"
    # Triggered sensors: exposure jitter is ~1 ms, and the next-nearest exposure is >30 ms
    # away, so 10 ms separates "this sweep's frame" from "a neighbouring sweep's frame".
    triggered_tolerance_ms: float = 10.0
    # Free-running sensors: half a 13 Hz radar period (~38 ms) is the worst case for a
    # healthy stream; beyond that a frame was dropped.
    free_running_tolerance_ms: float = 40.0


@asset(
    deps=[get_asset_key_for_model([nuscenes_dbt], "int_sensor_frames")],
    group_name="sync",
)
def synced_frames(context: AssetExecutionContext, config: SyncConfig) -> MaterializeResult:
    """sync.synced_frames: one row per (reference sweep, other channel).
    Also writes sync.trigger_offsets: the per-channel latency used for matching."""
    with duckdb.connect(str(duckdb_path())) as con:
        f = con.execute("""
            select scene_token, channel, sample_data_token, timestamp_us
            from intermediate.int_sensor_frames
            order by scene_token, channel, timestamp_us
        """).fetchnumpy()
        keyframe_dt = dict(con.execute("""
            select f.channel, list(f.timestamp_us - ref.timestamp_us)
            from intermediate.int_sensor_frames f
            join intermediate.int_sensor_frames ref
              on ref.sample_token = f.sample_token and ref.channel = ?
             and ref.is_key_frame
            where f.is_key_frame and f.channel <> ?
            group by 1
        """, [config.ref_channel, config.ref_channel]).fetchall())

        offsets = {ch: trigger_offset_us(dts) for ch, dts in keyframe_dt.items()}
        mode = {ch: "triggered" if off != 0 else "free_running" for ch, off in offsets.items()}
        tol_us = {
            ch: int(1000 * (config.triggered_tolerance_ms if m == "triggered"
                            else config.free_running_tolerance_ms))
            for ch, m in mode.items()
        }

        cols: dict[str, list] = {k: [] for k in [
            "scene_token", "ref_token", "ref_timestamp_us", "channel", "cand_token",
            "dt_us", "residual_us"]}
        channels = sorted(offsets)
        for scene in np.unique(f["scene_token"]):
            in_scene = f["scene_token"] == scene
            ref = in_scene & (f["channel"] == config.ref_channel)
            ref_ts = f["timestamp_us"][ref]
            for ch in channels:
                cand = in_scene & (f["channel"] == ch)
                m = match_nearest(ref_ts + offsets[ch], f["timestamp_us"][cand], SEARCH_CAP_US)
                cand_tokens = f["sample_data_token"][cand]
                n = int(ref.sum())
                cols["scene_token"] += [scene] * n
                cols["ref_token"] += f["sample_data_token"][ref].tolist()
                cols["ref_timestamp_us"] += ref_ts.tolist()
                cols["channel"] += [ch] * n
                cols["cand_token"] += [cand_tokens[i] if i >= 0 else None for i in m.idx]
                # match_nearest's dt is relative to the shifted target, i.e. the residual
                cols["residual_us"] += [int(r) if i >= 0 else None for i, r in zip(m.idx, m.dt_us)]
                cols["dt_us"] += [int(r) + offsets[ch] if i >= 0 else None
                                  for i, r in zip(m.idx, m.dt_us)]

        con.execute("create schema if not exists sync")
        con.register("offsets", pa.table({
            "channel": channels,
            "sync_mode": [mode[c] for c in channels],
            "trigger_offset_us": [offsets[c] for c in channels],
            "tolerance_us": [tol_us[c] for c in channels],
            "keyframe_pairs": [len(keyframe_dt[c]) for c in channels],
            "keyframe_dt_sd_us": [float(np.std(keyframe_dt[c])) for c in channels],
        }))
        con.execute("create or replace table sync.trigger_offsets as select * from offsets")
        con.register("matches", pa.table(cols))
        con.execute(f"""
            create or replace table sync.synced_frames as
            select m.*, o.sync_mode, o.trigger_offset_us,
                   coalesce(abs(m.residual_us) <= o.tolerance_us, false) as within_tolerance,
                   '{config.ref_channel}' as ref_channel
            from matches m join sync.trigger_offsets o using (channel)
        """)
        n_rows, n_ok = con.execute(
            "select count(*), count(*) filter (within_tolerance) from sync.synced_frames"
        ).fetchone()

    return MaterializeResult(metadata={
        "rows": n_rows,
        "within_tolerance_rate": round(n_ok / n_rows, 4),
        "trigger_offsets_ms": {c: offsets[c] / 1000 for c in channels},
    })


@asset(deps=[synced_frames], group_name="sync")
def sync_report(context: AssetExecutionContext) -> MaterializeResult:
    """Per-channel sync quality, a tolerance curve, and agreement with nuScenes keyframes."""
    with duckdb.connect(str(duckdb_path())) as con:
        con.execute("""
            create or replace table sync.sync_report as
            with m as (
                select s.*,
                       ref.is_key_frame as ref_is_key_frame,
                       ref.sample_token as ref_sample_token,
                       cand.is_key_frame as cand_is_key_frame,
                       cand.sample_token as cand_sample_token,
                       -- only accepted matches count as a use of a frame
                       sum(s.within_tolerance::int) over (partition by s.cand_token) as uses
                from sync.synced_frames s
                join intermediate.int_sensor_frames ref on ref.sample_data_token = s.ref_token
                left join intermediate.int_sensor_frames cand
                       on cand.sample_data_token = s.cand_token
            )
            select
                channel,
                any_value(sync_mode)                                      as sync_mode,
                any_value(trigger_offset_us) / 1000                       as offset_ms,
                count(*)                                                  as ref_sweeps,
                avg(within_tolerance::int)                                as match_rate,
                quantile_cont(abs(residual_us) / 1000, 0.5) filter (within_tolerance)
                                                                          as resid_p50_ms,
                quantile_cont(abs(residual_us) / 1000, 0.95) filter (within_tolerance)
                                                                          as resid_p95_ms,
                max(abs(residual_us) / 1000) filter (within_tolerance)    as resid_max_ms,
                avg((uses > 1)::int) filter (within_tolerance)            as reuse_rate,
                -- At lidar keyframes, is the chosen frame the one nuScenes paired with that
                -- sample? Offsets were estimated from these pairs, so this is a consistency
                -- check, not an independent accuracy measure.
                avg(coalesce(cand_is_key_frame and cand_sample_token = ref_sample_token,
                             false)::int) filter (ref_is_key_frame)       as keyframe_agreement
            from m
            group by channel
            order by sync_mode desc, offset_ms, channel  -- radars tie at offset 0
        """)
        report = con.execute("select * from sync.sync_report").fetchall()
        names = [d[0] for d in con.description]

        grid = ", ".join(f"({t})" for t in TOLERANCE_GRID_MS)
        con.execute(f"""
            create or replace table sync.sync_tolerance_curve as
            select channel, t.tolerance_ms,
                   -- no frame within the search cap counts as unmatched, not as missing
                   avg(coalesce(abs(residual_us) <= t.tolerance_ms * 1000, false)::int)
                       as match_rate
            from sync.synced_frames
            cross join (values {grid}) t(tolerance_ms)
            group by all
        """)
        long = con.execute("""
            select c.channel, list(c.match_rate order by c.tolerance_ms)
            from sync.sync_tolerance_curve c join sync.sync_report r using (channel)
            group by c.channel, r.sync_mode, r.offset_ms
            order by r.sync_mode desc, r.offset_ms, c.channel
        """).fetchall()
        curve = [(ch, *rates) for ch, rates in long]

    md = _report_markdown(names, report, curve)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(md)
    return MaterializeResult(metadata={"report": MetadataValue.md(md)})


def _fmt(v) -> str:
    if v is None:
        return "–"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def _report_markdown(names, report, curve) -> str:
    lines = [
        "# M1 time sync: LIDAR_TOP sweeps → one frame per channel",
        "",
        "Generated by the `sync_report` Dagster asset. dt = t_channel − t_lidar;",
        "residual = dt − trigger offset (the channel's fixed latency; 0 for free-running).",
        "Match rate uses 10 ms on the residual for triggered sensors, 40 ms for free-running.",
        "",
        "| " + " | ".join(names) + " |",
        "|" + "---|" * len(names),
        *("| " + " | ".join(_fmt(v) for v in row) + " |" for row in report),
        "",
        "## Match rate by tolerance on |residual| (ms)",
        "",
        "| channel | " + " | ".join(str(t) for t in TOLERANCE_GRID_MS) + " |",
        "|" + "---|" * (len(TOLERANCE_GRID_MS) + 1),
        *("| " + " | ".join(_fmt(v) for v in row) + " |" for row in curve),
        "",
    ]
    return "\n".join(lines)
