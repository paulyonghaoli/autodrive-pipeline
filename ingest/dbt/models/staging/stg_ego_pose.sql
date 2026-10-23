-- Vehicle pose in the global (map) frame: T_global<-ego, one per sample_data timestamp.
select
    token                                as ego_pose_token,
    "timestamp"                          as timestamp_us,
    make_timestamp("timestamp")          as captured_at,
    {{ vec3('translation', 't') }},
    {{ quat_wxyz('rotation') }}
from {{ source('raw', 'ego_pose') }}
