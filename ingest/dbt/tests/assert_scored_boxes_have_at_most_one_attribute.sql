-- nuscenes-devkit asserts at most one attribute per box in the 10 detection classes;
-- int_keyframe_boxes keeps only the first, so more than one would silently drop information.
select sample_annotation_token, n_attributes
from {{ ref('int_keyframe_boxes') }}
where detection_name is not null and n_attributes > 1
