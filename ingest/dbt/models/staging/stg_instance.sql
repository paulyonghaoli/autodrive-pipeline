-- One tracked object across a scene.
select
    token                                as instance_token,
    category_token,
    nbr_annotations,
    first_annotation_token,
    last_annotation_token
from {{ source('raw', 'instance') }}
