import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from paz.backend import angles
from paz.datasets.hands import MPIIHandJoints


def z_rotation_quaternion(theta):
    return np.array([0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2)])


def test_quaternion_to_rotation_matrix_z_rotation():
    theta = 0.7
    matrix = angles.quaternion_to_rotation_matrix(z_rotation_quaternion(theta))
    expected = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert np.allclose(matrix, expected, atol=1e-6)


def test_compact_axis_angle_recovers_z_rotation():
    theta = 0.7
    matrix = angles.quaternion_to_rotation_matrix(z_rotation_quaternion(theta))
    axis_angle = angles.rotation_matrix_to_compact_axis_angle(matrix)
    assert np.allclose(axis_angle, [0.0, 0.0, theta], atol=1e-6)


def test_compact_axis_angle_is_zero_at_identity():
    axis_angle = angles.rotation_matrix_to_compact_axis_angle(np.eye(3))
    assert np.array_equal(axis_angle, np.zeros(3))


def test_compact_axis_angle_is_finite_when_trace_exceeds_three():
    rotation = np.eye(3) * (1.0 + 1e-12)
    axis_angle = angles.rotation_matrix_to_compact_axis_angle(rotation)
    assert np.array_equal(axis_angle, np.zeros(3))


def test_compact_axis_angle_matches_scipy_rotation_vector():
    rotation_vector = np.array([0.2, -0.4, 0.7])
    rotation = Rotation.from_rotvec(rotation_vector).as_matrix()
    axis_angle = angles.rotation_matrix_to_compact_axis_angle(rotation)
    assert np.allclose(axis_angle, rotation_vector)


def rebuild_rotation(axis_angle):
    return Rotation.from_rotvec(axis_angle).as_matrix()


def build_half_turn(axis):
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    return 2.0 * np.outer(axis, axis) - np.eye(3)


@pytest.mark.parametrize("axis", [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, 3]])
def test_compact_axis_angle_recovers_half_turn(axis):
    rotation = build_half_turn(axis)
    axis_angle = angles.rotation_matrix_to_compact_axis_angle(rotation)
    assert np.isclose(np.linalg.norm(axis_angle), np.pi, atol=1e-5)
    assert np.allclose(rebuild_rotation(axis_angle), rotation, atol=1e-5)


def test_compact_axis_angle_of_x_half_turn():
    rotation = np.diag([1.0, -1.0, -1.0])
    axis_angle = angles.rotation_matrix_to_compact_axis_angle(rotation)
    assert np.allclose(np.abs(axis_angle), [np.pi, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("angle", [np.pi - 1e-3, 1e-3])
def test_compact_axis_angle_near_singular_angles(angle):
    rotation_vector = angle * np.array([2.0, -1.0, 2.0]) / 3.0
    rotation = rebuild_rotation(rotation_vector)
    axis_angle = angles.rotation_matrix_to_compact_axis_angle(rotation)
    assert np.allclose(axis_angle, rotation_vector, atol=1e-5)


def test_to_affine_matrix_structure():
    rotation = np.eye(3)
    affine = angles.to_affine_matrix(rotation, np.array([1.0, 2.0, 3.0]))
    assert affine.shape == (4, 4)
    assert np.allclose(affine[:3, 3], [1.0, 2.0, 3.0])
    assert np.allclose(affine[3], [0.0, 0.0, 0.0, 1.0])


def test_compute_orientation_vector_root_is_zero():
    keypoints = MPIIHandJoints.links_origin
    delta = angles.compute_orientation_vector(keypoints, MPIIHandJoints.parents)
    assert delta.shape == (21, 3)
    assert np.allclose(delta[0], 0.0)
    assert np.allclose(delta[2], keypoints[2] - keypoints[1])


def test_change_link_order_roundtrip():
    joints = np.arange(len(MPIIHandJoints.labels) * 3).reshape(-1, 3)
    mano = angles.change_link_order(
        joints, MPIIHandJoints.labels, angles.MANOHandJoints.labels)
    back = angles.change_link_order(
        mano, angles.MANOHandJoints.labels, MPIIHandJoints.labels)
    assert np.allclose(back, joints)


def random_unit_quaternions(seed=0):
    random_state = np.random.default_rng(seed)
    quaternions = random_state.normal(size=(21, 4))
    return quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)


def test_compute_relative_angles_shape_and_finite():
    relative = angles.compute_relative_angles(random_unit_quaternions())
    assert relative.shape == (21, 3)
    assert np.isfinite(relative).all()


def test_compute_relative_angles_finger_base_joints_are_zero():
    relative = angles.compute_relative_angles(random_unit_quaternions())
    for finger_base_joint in [1, 5, 9, 13, 17]:
        assert np.allclose(relative[finger_base_joint], 0.0)


def test_is_hand_open_all_fingers_bent_is_closed():
    relative_angles = np.zeros((21, 3))
    relative_angles[angles.HAND_PIP_JOINTS] = [1.0, 0.0, 0.0]
    assert angles.is_hand_open(relative_angles) is False


def test_is_hand_open_extended_fingers_is_open():
    assert angles.is_hand_open(np.zeros((21, 3))) is True


def test_is_hand_open_single_extended_finger_is_open():
    relative_angles = np.zeros((21, 3))
    relative_angles[angles.HAND_PIP_JOINTS] = [1.0, 0.0, 0.0]
    relative_angles[angles.HAND_PIP_JOINTS[0]] = [0.0, 0.0, 0.0]
    assert angles.is_hand_open(relative_angles) is True
