-- Each sensor stream is a linked list (prev/next). Time must strictly increase along it,
-- and each link must stay on the same sensor. Time sync assumes both.
select cur.sample_data_token, cur.timestamp_us, nxt.timestamp_us as next_timestamp_us
from {{ ref('stg_sample_data') }} cur
join {{ ref('stg_sample_data') }} nxt on nxt.sample_data_token = cur.next_token
where nxt.timestamp_us <= cur.timestamp_us
   or nxt.calibrated_sensor_token <> cur.calibrated_sensor_token
