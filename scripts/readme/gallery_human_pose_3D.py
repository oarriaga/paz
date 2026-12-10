# COCO val2017 image 785, CC BY 2.0
import argparse

import numpy as np
import paz
from paz.datasets import human36m
from scipy.optimize import least_squares

from style import CORAL, TEAL, GROUND, INK, GALLERY_SIZE
from style import load_coco_photo, downsample, to_uint8, draw_tag
from tile_vision import draw_people


def draw_pose_2D_and_3D(photo, x_range, view, H, W):
    intrinsics = paz.pinhole.intrinsics_from_HFOV(*photo.shape[:2], 70)
    args = least_squares, intrinsics, False
    estimate = paz.applications.EstimateHumanPose(*args)
    keypoints2D, poses3D, pose6D = estimate(photo)
    image = draw_people(paz.to_numpy(photo), keypoints2D)
    image = image[:, x_range[0]:x_range[1]]
    corner = (12, image.shape[0] - 60)
    image = draw_tag(image, "2D", corner, to_uint8(INK), 1.2)
    width = image.shape[0] * W // H - image.shape[1]
    shape = (image.shape[0], width, 3)
    skeleton = draw_skeleton3D(poses3D[0], view, shape)
    skeleton = draw_tag(skeleton, "3D", corner, to_uint8(INK), 1.2)
    image = np.concatenate([image, skeleton], axis=1)
    return downsample(paz.image.normalize(image), (H, W))


def draw_skeleton3D(pose3D, view, shape):
    joints = pose3D[human36m.args_to_joints3D]
    joints = joints - joints[0]
    rotation = compute_view_rotation(*view)
    floor = build_floor(joints) @ rotation.T
    joints = joints @ rotation.T
    center = (joints.max(axis=0) + joints.min(axis=0)) / 2.0
    scale = 0.75 * shape[0] / np.ptp(joints[:, 1])
    floor = project_to_panel(floor, center, scale, shape)
    points = project_to_panel(joints, center, scale, shape)
    image = np.full(shape, to_uint8(GROUND), np.uint8)
    floor_color = np.array(to_uint8(0.9 * GROUND))
    image = paz.draw.fill_polygon(image, floor, floor_color)
    return draw_links(paz.to_numpy(image), points)


def compute_view_rotation(yaw, pitch):
    yaw = np.array(paz.SO3.rotation_y(yaw))
    return np.array(paz.SO3.rotation_x(pitch)) @ yaw


def build_floor(joints):
    # A square under the feet makes the orthographic view read as 3D.
    feet = joints[:, 1].max()
    x, z = 450.0 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T
    return np.stack([x, np.full(4, feet), z], axis=1)


def project_to_panel(points, center, scale, shape):
    H, W = shape[:2]
    points = (points[:, :2] - center[:2]) * scale
    return (points + np.array([W / 2.0, H / 2.0])).astype(int)


def draw_links(image, points):
    links = zip(human36m.human_start_joints, range(1, len(points)))
    left_links = [3, 4, 5, 9, 10, 11]
    for link_arg, (parent, child) in enumerate(links):
        color = to_uint8(TEAL if link_arg in left_links else CORAL)
        image = paz.draw.line(image, points[parent], points[child], color, 6)
    for point in points:
        image = paz.draw.keypoint(image, point, to_uint8(INK), 6)
    return image


if __name__ == "__main__":
    description = "Draw the README 3D human pose gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--view", type=float, nargs=2, default=(0.6, -0.45))
    parser.add_argument("--output", default="gallery_human_pose_3D.png")
    args = parser.parse_args()
    args = load_coco_photo(785), (190, 520), args.view, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_pose_2D_and_3D(*args))
