{# Generic test: the model has exactly as many rows as compare_to. Returns a row on mismatch. #}
{% test row_count_matches(model, compare_to) %}
    select a.n as model_rows, b.n as expected_rows
    from (select count(*) as n from {{ model }}) a
    cross join (select count(*) as n from {{ compare_to }}) b
    where a.n <> b.n
{% endtest %}
