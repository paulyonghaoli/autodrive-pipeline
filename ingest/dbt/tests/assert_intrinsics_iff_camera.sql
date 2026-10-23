-- Cameras must have a 3x3 K with positive focal lengths; lidar and radar must have none.
select c.calibrated_sensor_token, s.channel, s.modality, c.fx, c.fy
from {{ ref('stg_calibrated_sensor') }} c
join {{ ref('stg_sensor') }} s using (sensor_token)
where (s.modality = 'camera' and not (c.fx > 0 and c.fy > 0))
   or (s.modality <> 'camera' and c.camera_intrinsic is not null)
