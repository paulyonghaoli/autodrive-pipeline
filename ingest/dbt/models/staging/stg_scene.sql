-- ~20 s drive segment. `description` is free text ("Night, rain, peds"); keyword flags are
-- derived downstream (dim_scene), not here: staging doesn't interpret.
select
    token                                as scene_token,
    log_token,
    name                                 as scene_name,
    description,
    nbr_samples,
    first_sample_token,
    last_sample_token
from {{ source('raw', 'scene') }}
