select
    token                                as map_token,
    category,
    filename,
    log_tokens::varchar[]                as log_tokens
from {{ source('raw', 'map') }}
