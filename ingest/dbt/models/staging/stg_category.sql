-- Hierarchical names, e.g. "human.pedestrian.adult", "vehicle.car".
select
    token                                as category_token,
    name                                 as category_name,
    split_part(name, '.', 1)             as category_group,
    description
from {{ source('raw', 'category') }}
