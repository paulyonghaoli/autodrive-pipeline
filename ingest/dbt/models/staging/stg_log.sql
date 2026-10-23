select
    token                                as log_token,
    logfile,
    vehicle,
    date_captured::date                  as date_captured,
    location
from {{ source('raw', 'log') }}
