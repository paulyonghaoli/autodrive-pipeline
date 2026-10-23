-- One row per sensor capture with everything time sync and frame transforms need:
-- which channel, which scene, when, and the tokens for its pose and calibration.
-- Joins live here so Python assets never re-derive them.
select
    d.sample_data_token,
    sc.scene_token,
    sc.scene_name,
    s.channel,
    s.modality,
    d.timestamp_us,
    d.is_key_frame,
    d.sample_token,
    d.ego_pose_token,
    d.calibrated_sensor_token,
    d.filename,
    d.width,
    d.height
from {{ ref('stg_sample_data') }} d
join {{ ref('stg_calibrated_sensor') }} c using (calibrated_sensor_token)
join {{ ref('stg_sensor') }} s using (sensor_token)
join {{ ref('stg_sample') }} smp using (sample_token)
join {{ ref('stg_scene') }} sc using (scene_token)
