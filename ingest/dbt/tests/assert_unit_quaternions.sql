-- Every rotation must be a unit quaternion. A non-unit q isn't a rotation: it scales points,
-- and a w/x swap in parsing usually shows up as garbage here or in the projection check.
with q as (
    select 'calibrated_sensor' as tbl, calibrated_sensor_token as token, qw, qx, qy, qz
    from {{ ref('stg_calibrated_sensor') }}
    union all
    select 'ego_pose', ego_pose_token, qw, qx, qy, qz from {{ ref('stg_ego_pose') }}
    union all
    select 'sample_annotation', sample_annotation_token, qw, qx, qy, qz
    from {{ ref('stg_sample_annotation') }}
)

select tbl, token, sqrt(qw*qw + qx*qx + qy*qy + qz*qz) as norm
from q
where abs(sqrt(qw*qw + qx*qx + qy*qy + qz*qz) - 1) > 1e-6
