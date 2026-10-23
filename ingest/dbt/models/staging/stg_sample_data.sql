-- One row per sensor capture (keyframes and sweeps). The spine of time sync in M1.
select
    token                                as sample_data_token,
    sample_token,
    ego_pose_token,
    calibrated_sensor_token,
    "timestamp"                          as timestamp_us,
    make_timestamp("timestamp")          as captured_at,
    is_key_frame,
    fileformat,
    filename,
    nullif(width, 0)                     as width,
    nullif(height, 0)                    as height,
    {{ null_if_empty('prev') }}          as prev_token,
    {{ null_if_empty('next') }}          as next_token
from {{ source('raw', 'sample_data') }}
