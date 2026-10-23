-- Fraction of the object visible across the 6 cameras, binned into 4 levels.
select
    token                                as visibility_token,
    level                                as visibility_level,
    description
from {{ source('raw', 'visibility') }}
