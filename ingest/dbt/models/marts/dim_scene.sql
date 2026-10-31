-- One row per scene with the weak labels M4's search is evaluated against.
-- The flags come from the free-text description written by the annotators ("Night, rain,
-- peds"), so they're weak ground truth: a scene can be rainy without saying so. M4 reports
-- precision against them and hand-labels where that isn't good enough.
select
    sc.scene_token,
    sc.scene_name,
    sc.description,
    sc.nbr_samples,
    l.location,
    l.date_captured,
    l.vehicle,
    regexp_matches(lower(sc.description), '\bnight\b')                       as is_night,
    -- "after rain" means wet roads, not rain falling: kept apart
    regexp_matches(lower(sc.description), '\brain\b')
        and not regexp_matches(lower(sc.description), 'after rain')          as is_rain,
    regexp_matches(lower(sc.description), 'after rain')                      as is_after_rain,
    starts_with(l.location, 'singapore')                                     as is_singapore
from {{ ref('stg_scene') }} sc
join {{ ref('stg_log') }} l using (log_token)
