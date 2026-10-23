"""Rigid transforms, quaternions, and pinhole camera projection. Pure numpy, no I/O.

Naming: T_a_b is a 4x4 homogeneous transform that maps points expressed in frame b into
frame a (p_a = T_a_b @ p_b). Reading right to left, subscripts cancel:
    T_cam_lidar = T_cam_ego @ T_ego_global @ T_global_ego @ T_ego_lidar

nuScenes sources:
    T_ego_sensor     calibrated_sensor (fixed per log)
    T_global_ego(t)  ego_pose, one per sample_data timestamp

Quaternions are (w, x, y, z), the nuScenes / pyquaternion order. scipy's
Rotation.from_quat expects (x, y, z, w): passing nuScenes values straight in gives a
valid-looking but wrong rotation, which is why the order is named everywhere.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


def quat_to_rot(q_wxyz: ArrayLike) -> np.ndarray:
    """3x3 rotation matrix from a (w, x, y, z) quaternion. Normalizes first."""
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64) / np.linalg.norm(q_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def se3(translation: ArrayLike, q_wxyz: ArrayLike) -> np.ndarray:
    """4x4 transform from a translation and a (w, x, y, z) rotation."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(q_wxyz)
    T[:3, 3] = translation
    return T


def inv_se3(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform: [R t]^-1 = [R^T, -R^T t]. Exact and cheaper than inv()."""
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def apply(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform (N, 3) points; returns (N, 3)."""
    return points @ T[:3, :3].T + T[:3, 3]


def lidar_to_camera(
    T_ego_lidar: np.ndarray,
    T_global_ego_at_lidar: np.ndarray,
    T_global_ego_at_cam: np.ndarray,
    T_ego_cam: np.ndarray,
) -> np.ndarray:
    """T_cam_lidar with ego-motion compensation.

    The lidar and camera fire at different times (up to ~40 ms apart in nuScenes), and the
    car moves in between. Going through the global frame, with the ego pose at *each*
    sensor's own timestamp, removes that motion. Using one pose for both (i.e.
    T_ego_cam^-1 @ T_ego_lidar) is the shortcut that smears points at speed.
    """
    return inv_se3(T_ego_cam) @ inv_se3(T_global_ego_at_cam) @ T_global_ego_at_lidar @ T_ego_lidar


@dataclass(frozen=True)
class Projection:
    uv: np.ndarray  # (M, 2) pixel coordinates of the kept points
    depth: np.ndarray  # (M,) distance along the optical axis, metres
    mask: np.ndarray  # (N,) which input points were kept


def project(
    points_cam: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    min_depth: float = 1.0,
    margin_px: float = 1.0,
) -> Projection:
    """Pinhole projection of camera-frame points (x right, y down, z forward).

    Points closer than `min_depth` are dropped *before* dividing by z. That removes points
    behind the camera (z < 0 would otherwise flip through the image) and the lidar's own
    returns from the car body. The filters match nuscenes-devkit's map_pointcloud_to_image
    (strict inequalities, 1 px border), so outputs compare one to one.
    """
    z = points_cam[:, 2]
    in_front = z > min_depth
    uvw = points_cam @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    in_image = (
        (uv[:, 0] > margin_px) & (uv[:, 0] < width - margin_px)
        & (uv[:, 1] > margin_px) & (uv[:, 1] < height - margin_px)
    )
    mask = in_front & in_image
    return Projection(uv=uv[mask], depth=z[mask], mask=mask)
