-- e.g. "pedestrian.moving", "vehicle.parked"
select
    token                                as attribute_token,
    name                                 as attribute_name,
    description
from {{ source('raw', 'attribute') }}
