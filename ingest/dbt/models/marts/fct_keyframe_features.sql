-- One row per keyframe: the structured features M4 searches and stratifies on, and M5's
-- evaluation slices. Counts use annotated boxes (with at least one lidar or radar point,
-- like the detection metric); distance is xy distance from the keyframe's LIDAR_TOP pose.
with boxes as (
    select sample_token, detection_name,
           sqrt((tx - ego_tx) ^ 2 + (ty - ego_ty) ^ 2) as dist_m
    from {{ ref('int_keyframe_boxes') }}
    where detection_name is not null and num_lidar_pts + num_radar_pts > 0
),

counts as (
    select
        sample_token,
        count(*) filter (where detection_name = 'pedestrian' and dist_m <= 20) as n_ped_20m,
        count(*) filter (where detection_name = 'pedestrian')                  as n_ped,
        count(*) filter (where detection_name in ('car', 'truck', 'bus', 'trailer',
                                                  'construction_vehicle')
                           and dist_m <= 50)                                    as n_vehicles_50m,
        count(*) filter (where detection_name in ('bicycle', 'motorcycle')
                           and dist_m <= 40)                                    as n_cyclists_40m,
        count(*) filter (where detection_name = 'construction_vehicle')         as n_construction,
        count(*) filter (where dist_m > 30)                                     as n_far_30m,
        min(dist_m)                                                             as nearest_object_m
    from boxes
    group by 1
),

-- Ego speed from the LIDAR_TOP poses either side of the keyframe (20 Hz, so ~0.1 s apart)
lidar as (
    select f.sample_token, f.is_key_frame, f.timestamp_us, p.tx, p.ty,
           lag(p.tx) over w as prev_tx, lag(p.ty) over w as prev_ty, lag(f.timestamp_us) over w as prev_t,
           lead(p.tx) over w as next_tx, lead(p.ty) over w as next_ty, lead(f.timestamp_us) over w as next_t
    from {{ ref('int_sensor_frames') }} f
    join {{ ref('stg_ego_pose') }} p using (ego_pose_token)
    where f.channel = 'LIDAR_TOP'
    window w as (partition by f.scene_token order by f.timestamp_us)
),

speed as (
    select sample_token,
           sqrt((coalesce(next_tx, tx) - coalesce(prev_tx, tx)) ^ 2
                + (coalesce(next_ty, ty) - coalesce(prev_ty, ty)) ^ 2)
           / nullif(1e-6 * (coalesce(next_t, timestamp_us) - coalesce(prev_t, timestamp_us)), 0)
               as ego_speed_mps
    from lidar
    where is_key_frame
)

select
    s.sample_token,
    s.scene_token,
    d.scene_name,
    s.timestamp_us,
    d.location,
    d.is_night,
    d.is_rain,
    d.is_singapore,
    coalesce(c.n_ped_20m, 0)        as n_ped_20m,
    coalesce(c.n_ped, 0)            as n_ped,
    coalesce(c.n_vehicles_50m, 0)   as n_vehicles_50m,
    coalesce(c.n_cyclists_40m, 0)   as n_cyclists_40m,
    coalesce(c.n_construction, 0)   as n_construction,
    coalesce(c.n_far_30m, 0)        as n_far_30m,
    c.nearest_object_m,
    sp.ego_speed_mps
from {{ ref('stg_sample') }} s
join {{ ref('dim_scene') }} d using (scene_token)
left join counts c using (sample_token)
left join speed sp using (sample_token)
