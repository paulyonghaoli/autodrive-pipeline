-- 3D box per object per keyframe, in the global frame.
-- nuScenes size order is [width, length, height]: another easy-to-flip convention.
select
    token                                as sample_annotation_token,
    sample_token,
    instance_token,
    visibility_token,
    attribute_tokens::varchar[]          as attribute_tokens,
    {{ vec3('translation', 't') }},
    (size::double[])[1]                  as width,
    (size::double[])[2]                  as length,
    (size::double[])[3]                  as height,
    {{ quat_wxyz('rotation') }},
    num_lidar_pts,
    num_radar_pts,
    {{ null_if_empty('prev') }}          as prev_token,
    {{ null_if_empty('next') }}          as next_token
from {{ source('raw', 'sample_annotation') }}
