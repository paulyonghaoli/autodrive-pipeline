{#
  Conventions for unpacking nuScenes JSON columns, defined once so every model agrees.
  The quaternion order is the classic bug: nuScenes (and pyquaternion) store [w, x, y, z];
  scipy's Rotation.from_quat expects [x, y, z, w]. Naming the columns qw..qz removes the guess.
#}

{% macro vec3(col, prefix) -%}
    ({{ col }}::double[])[1] as {{ prefix }}x,
    ({{ col }}::double[])[2] as {{ prefix }}y,
    ({{ col }}::double[])[3] as {{ prefix }}z
{%- endmacro %}

{% macro quat_wxyz(col, prefix='q') -%}
    ({{ col }}::double[])[1] as {{ prefix }}w,
    ({{ col }}::double[])[2] as {{ prefix }}x,
    ({{ col }}::double[])[3] as {{ prefix }}y,
    ({{ col }}::double[])[4] as {{ prefix }}z
{%- endmacro %}

{# nuScenes uses '' rather than null for "no prev/next" links #}
{% macro null_if_empty(col) -%}
    nullif({{ col }}, '')
{%- endmacro %}

{# Use the custom schema name as-is ("staging"), not dbt's default "<target>_staging" #}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {{ custom_schema_name if custom_schema_name else target.schema }}
{%- endmacro %}
