select
    token                                as sensor_token,
    channel,
    modality
from {{ source('raw', 'sensor') }}
