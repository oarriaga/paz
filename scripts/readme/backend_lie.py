import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, INK, BORDER, to_uint8
from panels import label
from tile_foundation import color_ramp


def draw_lie_figure(key, H, W):
    panel_H = (H - BORDER) // 2
    panel_W = (W - BORDER) // 2
    keys = jax.random.split(key, 2)
    rotations = draw_rotations(keys[0], panel_H, panel_W)
    poses = draw_poses(keys[1], panel_H, panel_W)
    line = np.full((panel_H, BORDER, 3), to_uint8(0.9 * GROUND), np.uint8)
    top = np.concatenate([rotations, line, poses], axis=1)
    bottom = draw_interpolation(H - panel_H - BORDER, top.shape[1])
    line = np.full((BORDER, top.shape[1], 3), to_uint8(0.9 * GROUND))
    return np.concatenate([top, line.astype(np.uint8), bottom], axis=0)


def draw_rotations(key, H, W):
    rotations = jax.vmap(paz.SO3.sample)(jax.random.split(key, 12))
    grid = jp.linspace(-4.2, 4.2, 4), jp.linspace(-2.2, 2.2, 3)
    columns, rows = jp.meshgrid(*grid)
    positions = jp.stack([columns.ravel(), rows.ravel(), jp.full(12, 9.0)], 1)
    transforms = jax.vmap(paz.SE3.to_affine_matrix)(rotations, positions)
    transforms = transforms @ paz.SE3.scaling(jp.full(3, 0.55))
    image = draw_cubes(transforms, H, W, [INK] * 12)
    return label(image, "SO3.sample")


def draw_poses(key, H, W):
    keys = jax.random.split(key, 10)
    poses = jax.vmap(paz.SE3.sample, (0, None, None))(keys, -2.5, 2.5)
    shift = paz.SE3.translation(jp.array([0.0, 0.0, 9.0]))
    transforms = shift @ poses @ paz.SE3.scaling(jp.full(3, 0.5))
    colors = [CORAL, TEAL, DANDELION, INK] * 3
    image = draw_cubes(transforms, H, W, colors[:10])
    return label(image, "SE3.sample")


def draw_interpolation(H, W):
    pose_A = paz.SE3.translation(jp.array([-6.0, 0.8, 14.0]))
    position_B = jp.array([4.5, -0.2, 11.0])
    pose_B = paz.SE3.xyz_rpy_to_matrix(position_B, jp.array([1.2, 2.4, 0.6]))
    steps = jp.linspace(0.0, 1.0, 9)
    interpolate = paz.lock(interpolate_pose, pose_A, pose_B)
    transforms = jax.vmap(interpolate)(steps)
    transforms = transforms @ paz.SE3.scaling(jp.full(3, 0.8))
    colors = list(color_ramp(steps, [TEAL, DANDELION, CORAL]))
    image = draw_cubes(transforms, H, W, colors)
    return label(image, "SE3.exp(t * SE3.log(A^-1 B))")


def interpolate_pose(step, pose_A, pose_B):
    relative = paz.SE3.log(paz.SE3.invert(pose_A) @ pose_B)
    return pose_A @ paz.SE3.exp(step * relative)


def draw_cubes(transforms, H, W, colors):
    intrinsics = paz.pinhole.intrinsics_from_HFOV(H, W, 70)
    camera_matrix = paz.pinhole.make_camera_matrix(intrinsics, jp.eye(4))
    image = np.full((H, W, 3), to_uint8(GROUND), np.uint8)
    colors = [to_uint8(color) for color in colors]
    return paz.draw.poses(image, transforms, camera_matrix, 1, 2, colors)


if __name__ == "__main__":
    description = "Draw the README paz.SO3 and paz.SE3 figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="backend_lie.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    image = draw_lie_figure(key, args.height, args.width)
    paz.image.write(args.output, image)
