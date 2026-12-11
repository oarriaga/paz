from collections import namedtuple
import cv2
import numpy as np
import jax.numpy as jp
import paz


LEVENBERG_MARQUARDT = cv2.SOLVEPNP_ITERATIVE
EPNP = cv2.SOLVEPNP_EPNP
MIN_REQUIRED_POINTS = 4

Pose6D = namedtuple("Pose6D", ["rotation_vector", "translation"])


def build_cube_corners(width, height, depth):
    """Build the 3D points of a cube in the openCV coordinate system:
                               4--------1
                              /|       /|
                             / |      / |
                            3--------2  |
                            |  8_____|__5
                            | /      | /
                            |/       |/
                            7--------6

                   Z (depth)
                  /
                 /_____X (width)
                 |
                 |
                 Y (height)

    # Arguments
        height: float, height of the 3D box.
        width: float,  width of the 3D box.
        depth: float,  width of the 3D box.

    # Returns
        Numpy array of shape ``(8, 3)'' corresponding to 3D keypoints of a cube
    """
    half_height, half_width, half_depth = height / 2.0, width / 2.0, depth / 2.0
    point1 = [+half_width, -half_height, +half_depth]
    point2 = [+half_width, -half_height, -half_depth]
    point3 = [-half_width, -half_height, -half_depth]
    point4 = [-half_width, -half_height, +half_depth]
    point5 = [+half_width, +half_height, +half_depth]
    point6 = [+half_width, +half_height, -half_depth]
    point7 = [-half_width, +half_height, -half_depth]
    point8 = [-half_width, +half_height, +half_depth]
    points = [point1, point2, point3, point4, point5, point6, point7, point8]
    return jp.array(points)


def project_points3D(points3D, pose6D, camera):
    args = (pose6D.translation, camera.intrinsics, camera.distortion)
    points2D, _ = cv2.projectPoints(points3D, pose6D.rotation_vector, *args)
    points2D = jp.squeeze(points2D, axis=1)  # openCV shape (num_points, 1, 2)
    return points2D


def draw_boxes3D(image, poses, points3D, camera, color, thickness=5, radius=2):
    for pose in poses:
        points2D = project_points3D(points3D, pose, camera)
        points2D = paz.to_numpy(points2D).astype(np.int32)
        paz.draw.cube(image, points2D, color, thickness, radius)
    return image


def solve_PnP(points2D, points3D, camera, solver=LEVENBERG_MARQUARDT):
    points2D = np.array(points2D, np.float64).reshape((len(points3D), 1, 2))
    args = (camera.intrinsics, camera.distortion, None, None, False, solver)
    (_, rotation_vector, translation) = cv2.solvePnP(points3D, points2D, *args)
    return Pose6D(rotation_vector, translation)


def solve_PnP_RANSAC(points2D, points3D, camera, inlier_thresh=5.0,
                     iterations=100):
    if len(points3D) < MIN_REQUIRED_POINTS:
        return None
    points2D = np.array(points2D, np.float64).reshape((len(points3D), 1, 2))
    points3D = np.array(points3D, np.float64)
    args = (camera.intrinsics, camera.distortion, None, None, False,
            iterations, inlier_thresh, 0.99, None, EPNP)
    success, rotation, translation, inliers = cv2.solvePnPRansac(
        points3D, points2D, *args)
    if not success:
        return None
    return Pose6D(rotation, translation)


def build_face_points3D():
    points3D = np.array(
        [
            [-220, 1138, 678],  # left--center-eye
            [+220, 1138, 678],  # right-center-eye
            [-131, 1107, 676],  # left--eye close to nose
            [-294, 1123, 610],  # left--eye close to ear
            [+131, 1107, 676],  # right-eye close to nose
            [+294, 1123, 610],  # right-eye close to ear
            [-106, 1224, 758],  # left--eyebrow close to nose
            [-375, 1208, 585],  # left--eyebrow close to ear
            [+106, 1224, 758],  # right-eyebrow close to nose
            [+375, 1208, 585],  # right-eyebrow close to ear
            [0.0, 919, 909],  # nose
            [-183, 683, 691],  # lefty-lip
            [+183, 683, 691],  # right-lip
            [0.0, 754, 826],  # up---lip
            [0.0, 645, 815],  # down-lip
        ]
    )

    # Turned into OpenCV camera axes (y down, z away from the viewer), so a
    # face looking at the camera has no rotation, and mirrored in x, so the
    # subject's left eye lies on the image right as in the keypoint order.
    axes = np.array([-1.0, -1.0, -1.0])
    return (points3D - np.mean(points3D, axis=0)) * axes


def solve_head_PnP(points2D, points3D, camera):
    """Solves the head pose starting from a face 1 m in front of the camera.

    Face points are close to planar, so an unguided solver also fits the
    mirrored pose that faces away from the camera or lies behind it.
    """
    points2D = np.array(points2D, np.float64).reshape((len(points3D), 1, 2))
    rotation_vector = np.zeros((3, 1))
    translation = np.array([[0.0], [0.0], [7000.0]])
    guess = (rotation_vector, translation, True, LEVENBERG_MARQUARDT)
    args = (points3D, points2D, camera.intrinsics, camera.distortion, *guess)
    _, rotation_vector, translation = cv2.solvePnP(*args)
    return Pose6D(rotation_vector, translation)


def build_head_corners():
    """Builds the corners of a box around the head of the face model.

    The face points are about 7 units per millimetre, so the box is a head
    of about 140 x 200 x 170 mm. The points lie on the face, so its centre
    sits behind and above their centroid instead of at it.
    """
    head_center = jp.array([0.0, -60.0, 450.0])
    return build_cube_corners(1000, 1400, 1200) + head_center


def HeadPoseKeypointNet2D32(camera, box_scale=1.2, draw=None):
    """Estimates the 6D head pose of each detected face with PnP.

    # Arguments
    - `camera`: Camera with the `intrinsics` used to solve PnP.
    - `box_scale`: Factor that scales each squared face box before cropping.
    - `draw`: `None` draws a 3D box per pose. A callable is called as
      `draw(image, poses6D)`. Any other value, such as `False`, disables
      drawing.

    # Returns
    Callable taking an image. Without drawing it returns a list with one
    `Pose6D` per detected face. With drawing it returns
    `(poses6D, drawn_image)`.
    """
    detect = paz.models.HaarCascadeFrontalFaceDetector(draw=False)
    estimate_keypoints = paz.applications.FaceKeypointNet2D32(draw=False)
    points3D = build_face_points3D()
    camera.intrinsics = paz.to_numpy(camera.intrinsics)
    # camera.distortion = paz.to_numpy(camera.distortion)  # TODO
    solve_pose = paz.lock(solve_head_PnP, points3D, camera)

    if draw is None:
        cube = paz.to_numpy(build_head_corners())
        draw = paz.lock(draw_boxes3D, cube, camera, paz.draw.GREEN, 3, 5)

    def call(image):
        boxes = paz.detection.get_boxes(detect(image))
        boxes = paz.boxes.remove_invalid(boxes)
        boxes = paz.boxes.square(boxes)
        boxes = paz.boxes.scale(boxes, box_scale, box_scale)
        boxes = paz.boxes.clip(boxes, *paz.image.get_size(image))
        boxes = paz.cast(boxes, "int32")
        poses6D = []
        for box in boxes:
            keypoints = estimate_keypoints(paz.image.crop(image, box))
            keypoints = paz.points2D.shift_to_box_origin(keypoints, box)
            poses6D.append(solve_pose(keypoints))
        return poses6D

    return (lambda x: (y := call(x), draw(x, y))) if callable(draw) else call
