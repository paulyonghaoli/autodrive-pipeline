-- Every 3D box annotation with what detection training and evaluation need: its nuScenes
-- detection class, attribute, velocity, and the keyframe's LIDAR_TOP ego pose.
-- Still in the global frame; detect/ moves boxes into the keyframe's ego frame.
--
-- Class mapping and velocity follow nuscenes-devkit (eval/detection/utils.py
-- category_to_detection_name, and NuScenes.box_velocity), so our metric can match the
-- devkit's. Categories outside the 10 detection classes keep detection_name = null: they're
-- kept because evaluation needs the bicycle racks (bikes parked in a rack are not scored).
with ann as (
    select a.*, s.timestamp_us, s.scene_token, c.category_name
    from {{ ref('stg_sample_annotation') }} a
    join {{ ref('stg_sample') }} s using (sample_token)
    join {{ ref('stg_instance') }} i using (instance_token)
    join {{ ref('stg_category') }} c using (category_token)
),

-- Velocity from the neighbouring annotations of the same object: centred difference when
-- both exist, one-sided otherwise, null if the gap is too long (1.5 s, doubled when centred).
vel as (
    select
        a.sample_annotation_token,
        coalesce(n.tx, a.tx) - coalesce(p.tx, a.tx) as dx,
        coalesce(n.ty, a.ty) - coalesce(p.ty, a.ty) as dy,
        1e-6 * (coalesce(n.timestamp_us, a.timestamp_us)
                - coalesce(p.timestamp_us, a.timestamp_us)) as dt_s,
        case when p.sample_annotation_token is not null
              and n.sample_annotation_token is not null then 3.0 else 1.5 end as max_dt_s
    from ann a
    left join ann p on p.sample_annotation_token = a.prev_token
    left join ann n on n.sample_annotation_token = a.next_token
),

-- The pose evaluation measures range from: the keyframe's LIDAR_TOP capture
lidar_pose as (
    select f.sample_token, p.tx as ego_tx, p.ty as ego_ty, p.tz as ego_tz,
           p.qw as ego_qw, p.qx as ego_qx, p.qy as ego_qy, p.qz as ego_qz
    from {{ ref('int_sensor_frames') }} f
    join {{ ref('stg_ego_pose') }} p using (ego_pose_token)
    where f.channel = 'LIDAR_TOP' and f.is_key_frame
)

select
    a.sample_annotation_token,
    a.sample_token,
    a.scene_token,
    a.instance_token,
    a.timestamp_us,
    a.category_name,
    case
        when a.category_name = 'movable_object.barrier' then 'barrier'
        when a.category_name = 'vehicle.bicycle' then 'bicycle'
        when a.category_name in ('vehicle.bus.bendy', 'vehicle.bus.rigid') then 'bus'
        when a.category_name = 'vehicle.car' then 'car'
        when a.category_name = 'vehicle.construction' then 'construction_vehicle'
        when a.category_name = 'vehicle.motorcycle' then 'motorcycle'
        when a.category_name in ('human.pedestrian.adult', 'human.pedestrian.child',
                                 'human.pedestrian.construction_worker',
                                 'human.pedestrian.police_officer') then 'pedestrian'
        when a.category_name = 'movable_object.trafficcone' then 'traffic_cone'
        when a.category_name = 'vehicle.trailer' then 'trailer'
        when a.category_name = 'vehicle.truck' then 'truck'
    end as detection_name,
    -- The devkit requires at most one attribute per scored box; '' when there is none
    coalesce(attr.attribute_name, '') as attribute_name,
    len(a.attribute_tokens) as n_attributes,
    a.tx, a.ty, a.tz, a.width, a.length, a.height, a.qw, a.qx, a.qy, a.qz,
    case when v.dt_s > 0 and v.dt_s <= v.max_dt_s then v.dx / v.dt_s end as vx,
    case when v.dt_s > 0 and v.dt_s <= v.max_dt_s then v.dy / v.dt_s end as vy,
    a.num_lidar_pts,
    a.num_radar_pts,
    lp.ego_tx, lp.ego_ty, lp.ego_tz, lp.ego_qw, lp.ego_qx, lp.ego_qy, lp.ego_qz
from ann a
join vel v using (sample_annotation_token)
join lidar_pose lp using (sample_token)
left join {{ ref('stg_attribute') }} attr
    on attr.attribute_token = a.attribute_tokens[1]
