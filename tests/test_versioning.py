from autodrive.versioning import canonical_json, fingerprint_files, version_of


def test_version_ignores_key_order():
    assert version_of({"a": 1, "b": [1, 2]}) == version_of({"b": [1, 2], "a": 1})


def test_version_changes_with_any_input():
    base = {"source": "x", "code": "y", "config": {"tolerance_ms": 10}}
    changed = {**base, "config": {"tolerance_ms": 11}}
    assert version_of(base) != version_of(changed)


def test_canonical_json_is_compact_and_sorted():
    assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'


def test_fingerprint_depends_on_content_and_name_not_order(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1\n")
    b.write_text("y = 2\n")
    fp = fingerprint_files([a, b], tmp_path)
    assert fp == fingerprint_files([b, a], tmp_path)

    a.write_text("x = 2\n")
    assert fingerprint_files([a, b], tmp_path) != fp

    a.write_text("x = 1\n")
    a.rename(tmp_path / "c.py")
    assert fingerprint_files([tmp_path / "c.py", b], tmp_path) != fp
