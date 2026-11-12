"""The viewer's two places to be silently wrong: the camera matrix it hands the page, and
which files it agrees to serve."""

import os
from pathlib import Path

import numpy as np
import pytest
from dotenv import load_dotenv

load_dotenv()

from viewer import server


def test_repo_file_serves_docs_and_code_but_never_secrets_or_outside_the_repo():
    assert server.repo_file("README.md").name == "README.md"
    assert server.repo_file("detect/model.py").name == "model.py"
    assert server.repo_file("Makefile").name == "Makefile"
    for bad in (".env", ".env.example", "../../../etc/passwd", ".git/config", "uv.lock",
                "viewer/../.env", "/etc/passwd"):
        with pytest.raises(FileNotFoundError):
            server.repo_file(bad)


def _have_index() -> bool:
    from detect.index import index_path

    db = os.environ.get("DUCKDB_PATH")
    return bool(db) and Path(db).exists() and index_path(db).exists()


@pytest.mark.skipif(not _have_index(), reason="needs the DuckDB and `make detect-index`")
def test_camera_matrix_projects_like_the_gallery():
    """P = K [R|t] must put a box centre on the same pixel as detect.gallery's
    to_cam -> K chain (M1's ego-motion-compensated transform)."""
    from detect.gallery import cameras, to_cam
    data = server.Data()
    token = next(t for t, r in data.rows.items() if len(r["labels"]) > 5)
    kf = server.keyframe(data, token, None, 0.3)
    assert len(kf["cameras"]) == 6 and kf["cameras"][1]["channel"] == "CAM_FRONT"
    T_key = np.asarray(data.rows[token]["T_global_ego"], dtype=np.float64).reshape(4, 4)
    ref = cameras(data.cursor(), token)
    boxes = np.array([g["b"][:3] for g in kf["gt"]])
    for cam in kf["cameras"]:
        c = to_cam(ref[cam["channel"]], T_key, boxes)
        front = c[:, 2] > 1
        want = (c[front] @ ref[cam["channel"]]["K"].T)
        want = want[:, :2] / want[:, 2:]
        P = np.asarray(cam["P"])
        got = np.c_[boxes[front], np.ones(front.sum())] @ P.T
        np.testing.assert_allclose(got[:, :2] / got[:, 2:], want, atol=1e-6)
        np.testing.assert_allclose(got[:, 2], c[front, 2], atol=1e-9)  # third row = depth
