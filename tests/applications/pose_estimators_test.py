import cv2
import jax.numpy as jp
import numpy as np

import paz
from paz.applications.pose_estimators import HeadPoseKeypointNet2D32
from paz.applications.pose_estimators import build_face_points3D
from paz.applications.pose_estimators import build_head_corners
from paz.applications.pose_estimators import solve_head_PnP


def build_fake_face_detector(draw):
    """Detects one face next to the left border, padded like Haar cascades."""
    detections = jp.array([[8, 21, 142, 155, 0], [-1, -1, -1, -1, 0]])
    return lambda image: detections


def build_fake_keypoint_estimator(draw):
    keypoints = build_face_points3D()[:, :2] / 20.0 + 80.0
    return lambda image: keypoints


def test_HeadPoseKeypointNet2D32_keeps_face_at_image_border(monkeypatch):
    name = "HaarCascadeFrontalFaceDetector"
    monkeypatch.setattr(paz.models, name, build_fake_face_detector)
    name = "FaceKeypointNet2D32"
    monkeypatch.setattr(paz.applications, name, build_fake_keypoint_estimator)
    camera = paz.backend.camera.Camera()
    camera.intrinsics = np.array([[200.0, 0, 100], [0, 200.0, 90], [0, 0, 1]])
    estimate_poses = HeadPoseKeypointNet2D32(camera, draw=False)
    poses6D = estimate_poses(np.zeros((180, 200, 3), "uint8"))
    assert len(poses6D) == 1


def test_solve_head_PnP_finds_face_in_front_of_camera():
    camera = paz.backend.camera.Camera()
    camera.intrinsics = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    points3D = build_face_points3D()
    rotation_vector = np.array([0.1, -0.2, 0.05])
    translation = np.array([200.0, -300.0, 4000.0])
    args = rotation_vector, translation, camera.intrinsics, None
    points2D = cv2.projectPoints(points3D, *args)[0][:, 0]
    pose = solve_head_PnP(points2D, points3D, camera)
    assert np.allclose(pose.rotation_vector.ravel(), rotation_vector, atol=1e-3)
    assert np.allclose(pose.translation.ravel(), translation, atol=1.0)


def test_build_head_corners_lie_behind_the_face_points():
    corners = np.asarray(build_head_corners())
    face_depth = build_face_points3D()[:, 2].mean()
    assert corners[:, 2].mean() > face_depth
