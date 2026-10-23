-- Keyframe (2 Hz): the moment all sensors are annotated together.
select
    token                                as sample_token,
    scene_token,
    "timestamp"                          as timestamp_us,
    make_timestamp("timestamp")          as captured_at,
    {{ null_if_empty('prev') }}          as prev_token,
    {{ null_if_empty('next') }}          as next_token
from {{ source('raw', 'sample') }}
