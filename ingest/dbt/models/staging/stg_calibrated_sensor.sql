-- Sensor mounting: T_ego<-sensor, plus the pinhole intrinsics K for cameras.
-- K is [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]; lidar and radar have [] in the source.
with src as (
    select
        *,
        case when json_array_length(camera_intrinsic) = 3
             then camera_intrinsic::double[][] end as k
    from {{ source('raw', 'calibrated_sensor') }}
)

select
    token                                as calibrated_sensor_token,
    sensor_token,
    {{ vec3('translation', 't') }},
    {{ quat_wxyz('rotation') }},
    k                                    as camera_intrinsic,
    k[1][1]                              as fx,
    k[2][2]                              as fy,
    k[1][3]                              as cx,
    k[2][3]                              as cy
from src
