import numpy as np
import pytest
from pyquaternion import Quaternion

from autodrive.frames import apply, inv_se3, lidar_to_camera, project, quat_to_rot, se3


def random_quat(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def test_identity_quaternion():
    assert np.allclose(quat_to_rot([1, 0, 0, 0]), np.eye(3))


def test_yaw_90_maps_x_to_y():
    # rotation of +90 deg about z: (w, x, y, z) = (cos 45, 0, 0, sin 45)
    R = quat_to_rot([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])


def test_quaternion_order_matters():
    # The classic bug: reading (w, x, y, z) as (x, y, z, w) still gives a rotation, a wrong one
    q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert not np.allclose(quat_to_rot(q), quat_to_rot(np.roll(q, -1)))


def test_matches_pyquaternion_on_random_rotations():
    # pyquaternion is what nuscenes-devkit uses, so agreeing with it pins the convention
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = random_quat(rng)
        assert np.allclose(quat_to_rot(q), Quaternion(q).rotation_matrix, atol=1e-12)


def test_rotation_is_orthonormal_and_normalizes_input():
    R = quat_to_rot([2.0, 0.4, -0.2, 1.0])  # not unit length
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_inverse_round_trip():
    rng = np.random.default_rng(1)
    T = se3(rng.normal(size=3) * 10, random_quat(rng))
    assert np.allclose(T @ inv_se3(T), np.eye(4))
    pts = rng.normal(size=(50, 3)) * 20
    assert np.allclose(apply(inv_se3(T), apply(T, pts)), pts)


def test_composition_order():
    # Sensor 1 m ahead of the ego origin, ego 10 m along global x: a point at the sensor
    # origin is at x = 11 globally. Swapping the order would give the same answer here
    # only because there's no rotation, so add a yaw to make the order observable.
    T_ego_sensor = se3([1, 0, 0], [1, 0, 0, 0])
    yaw90 = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
    T_global_ego = se3([10, 0, 0], yaw90)
    p = apply(T_global_ego @ T_ego_sensor, np.zeros((1, 3)))
    assert np.allclose(p, [[10, 1, 0]])  # the 1 m offset is rotated onto global y


def test_lidar_to_camera_without_motion_is_static_extrinsics():
    rng = np.random.default_rng(2)
    T_ego_lidar = se3(rng.normal(size=3), random_quat(rng))
    T_ego_cam = se3(rng.normal(size=3), random_quat(rng))
    pose = se3(rng.normal(size=3) * 100, random_quat(rng))
    T = lidar_to_camera(T_ego_lidar, pose, pose, T_ego_cam)
    assert np.allclose(T, inv_se3(T_ego_cam) @ T_ego_lidar)


def test_ego_motion_compensation_shifts_points_by_the_motion():
    # Car drives 0.4 m forward (10 m/s * 40 ms) between lidar and camera. A point fixed in
    # the world is 0.4 m closer to the camera than it was to the lidar.
    identity = se3([0, 0, 0], [1, 0, 0, 0])
    at_lidar = identity
    at_cam = se3([0.4, 0, 0], [1, 0, 0, 0])
    T = lidar_to_camera(identity, at_lidar, at_cam, identity)
    assert np.allclose(apply(T, np.array([[20.0, 0, 0]])), [[19.6, 0, 0]])


K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])


def test_point_on_optical_axis_lands_on_principal_point():
    p = project(np.array([[0, 0, 10.0]]), K, 1600, 900)
    assert np.allclose(p.uv, [[800, 450]])
    assert p.depth.tolist() == [10.0]


def test_points_behind_or_too_close_are_dropped():
    pts = np.array([[0, 0, -10.0], [0, 0, 0.5], [0, 0, 1.0], [0, 0, 1.01]])
    assert project(pts, K, 1600, 900).mask.tolist() == [False, False, False, True]


def test_points_outside_image_are_dropped():
    # x/z = 1 -> u = 1800, beyond 1600 px; y/z = -1 -> v = -550
    pts = np.array([[10.0, 0, 10], [0, -10.0, 10], [1.0, 1.0, 10]])
    assert project(pts, K, 1600, 900).mask.tolist() == [False, False, True]
