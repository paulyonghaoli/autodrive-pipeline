"""Benchmark plumbing that needs no data: process-group cleanup and the report."""

import json
import os
import sys
import time

from bench import report
from bench.run import run_isolated

# A parent that leaves a grandchild behind and writes its pid, like a harness whose
# DataLoader workers outlive it.
LEAKER = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(float(sys.argv[2]))
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # killed but not yet reaped by init still answers kill(0); check it's not a zombie
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except FileNotFoundError:  # reaped between the two checks
        return False


def _wait_dead(pid: int, s: float = 5.0) -> bool:
    deadline = time.monotonic() + s
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def _leaked_pid(tmp_path, parent_sleep: float, timeout: float):
    pid_file = tmp_path / "child.pid"
    r = run_isolated([sys.executable, "-c", LEAKER, str(pid_file), str(parent_sleep)], timeout)
    return r, int(pid_file.read_text())


def test_timeout_kills_the_whole_process_group(tmp_path):
    r, child = _leaked_pid(tmp_path, parent_sleep=60, timeout=2)
    assert r is None
    assert _wait_dead(child), "grandchild outlived the timed-out run"


def test_finished_run_reaps_leaked_children(tmp_path):
    r, child = _leaked_pid(tmp_path, parent_sleep=0.5, timeout=30)
    assert r is not None and r[0] == 0
    assert _wait_dead(child)


def _write(tmp_path, name, runs):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in runs) + "\n")
    return p


def test_report_names_suite_once_and_collapses_repeated_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OUT", tmp_path / "out")
    cfg = {"reader": "parquet_map", "cache": "cold", "step_ms": 50}
    ok = {"config": {**cfg, "reader": "wds"}, "samples_per_s": 39.0, "data_wait_fraction": 0.6}
    fail = {"config": cfg, "error": "timeout after 1800s"}
    path = _write(tmp_path, "baseline-cold-20261027-191437.jsonl", [ok, fail, fail])
    out = report.main([str(path)])
    assert out.name == "m2_baseline-cold.md"
    md = out.read_text()
    assert md.count("timeout after 1800s") == 1 and "(×2)" in md


def test_report_name_carries_the_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OUT", tmp_path / "out")
    run = {"config": {"reader": "wds", "cache": "cold"}, "samples_per_s": 55.0,
           "data_wait_fraction": 0.5, "env": {"gpu": "NVIDIA GeForce RTX 5090 Laptop GPU"}}
    path = _write(tmp_path, "baseline-cold-20261029-190527.jsonl", [run])
    assert report.main([str(path)]).name == "m2_baseline-cold-rtx5090.md"


def test_report_name_carries_the_replica_scale(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OUT", tmp_path / "out")
    run = {"config": {"reader": "wds", "cache": "cold", "variant": "wds-x16"},
           "samples_per_s": 55.0, "data_wait_fraction": 0.5,
           "env": {"gpu": "NVIDIA GeForce RTX 5090 Laptop GPU"}}
    path = _write(tmp_path, "baseline-cold-20261029-190527.jsonl", [run])
    assert report.main([str(path)]).name == "m2_baseline-cold-x16-rtx5090.md"
