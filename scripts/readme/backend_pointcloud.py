import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, INK, tile_panels, to_uint8
from panels import compute_panel_shape, label
from hero import build_ground
from gallery_tracking import build_objects
from tile_foundation import color_ramp


def draw_pointcloud_figure(key, H, W):
    grid = (2, 4)
    shape = compute_panel_shape(H, W, grid)
    intrinsics = paz.graphics.camera.compute_intrinsics(1.3, *shape)
    image, depth = render_scene(shape, intrinsics)
    cloud = paz.pointcloud.from_depth(depth, intrinsics)
    cloud = cloud[depth.ravel() > 0.0]
    view = build_second_view(cloud)
    project = paz.lock(project_points, view, intrinsics, shape)
    keys = jax.random.split(key, 3)
    noisy = add_outliers(keys[0], cloud[::3])
    normal, offset, inliers = paz.plane.fit_RANSAC(keys[1], cloud, None, 200)
    downsampled = paz.pointcloud.voxel_downsample(cloud, 0.25)
    panels = [
        label(image, "graphics.render"),
        label(colorize_depth(depth), "depth"),
        label(draw_second_view(cloud, view, intrinsics, shape), "to_depth"),
        label(splat(project(downsampled), INK, shape), "voxel_downsample"),
        label(splat(project(noisy), CORAL, shape), "with outliers"),
        label(draw_filtered(noisy, project, shape), "remove_outliers"),
        label(draw_inliers(cloud, inliers, project, shape), "fit_RANSAC"),
        label(splat(project(cloud[~inliers]), DANDELION, shape), "off-plane"),
    ]
    return tile_panels(jp.stack(panels), grid)


def render_scene(shape, intrinsics):
    pose = paz.SE3.view_transform(*build_view())
    objects = build_objects(TEAL)
    scene = paz.graphics.Scene([build_ground()] + objects)
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-8.0, 12.0, 6.0]))
    args = shape, intrinsics, pose, scene, None, light, (1, 1), 2**12
    image, depth = jax.jit(paz.lock(paz.graphics.render, *args))()
    return paz.image.denormalize(jp.clip(image, 0.0, 1.0)), depth


def build_view():
    eye, target = jp.array([0.5, 8.5, 5.0]), jp.array([0.1, 0.5, -0.4])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_second_view(cloud):
    center = jp.median(cloud, axis=0)
    shift = paz.SE3.translation(center + jp.array([0.0, 0.0, 1.0]))
    turn = paz.SE3.rotation_y(-0.6) @ paz.SE3.rotation_x(0.6)
    return shift @ turn @ paz.SE3.translation(-center)


def colorize_depth(depth):
    valid = depth > 0.0
    low, high = jp.min(jp.where(valid, depth, jp.inf)), jp.max(depth)
    scaled = (depth - low) / (high - low)
    image = color_ramp(scaled, [DANDELION, CORAL, TEAL, INK])
    image = jp.where(valid[..., None], image, GROUND)
    return paz.image.denormalize(image)


def draw_second_view(cloud, view, intrinsics, shape):
    moved = paz.pointcloud.transform(cloud, view)
    depth = paz.pointcloud.to_depth(moved, intrinsics, *shape)
    return colorize_depth(depth)


def project_points(cloud, view, intrinsics, shape):
    moved = paz.pointcloud.transform(cloud, view)
    camera_matrix = paz.pinhole.make_camera_matrix(intrinsics, jp.eye(4))
    project = jax.vmap(paz.pinhole.project_to_2D, (None, 0))
    pixels = jp.round(project(camera_matrix, moved)).astype(int)
    H, W = shape
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < W - 1)
    inside = inside & (pixels[:, 1] >= 0) & (pixels[:, 1] < H - 1)
    return pixels[inside & (moved[:, 2] > 0.0)]


def splat(pixels, color, shape):
    image = np.full((*shape, 3), to_uint8(GROUND), np.uint8)
    return add_points(image, pixels, color)


def add_points(image, pixels, color):
    columns, rows = np.asarray(pixels).T
    for row_shift, column_shift in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        image[rows + row_shift, columns + column_shift] = to_uint8(color)
    return image


def add_outliers(key, cloud):
    low, high = jp.min(cloud, axis=0), jp.max(cloud, axis=0)
    span = high - low
    shape = (len(cloud) // 20, 3)
    outliers = jax.random.uniform(key, shape, float, low - span, high + span)
    return jp.concatenate([cloud, outliers])


def draw_filtered(cloud, project, shape):
    filtered = paz.pointcloud.remove_outliers(cloud, 2.0)
    return splat(project(filtered), INK, shape)


def draw_inliers(cloud, inliers, project, shape):
    image = splat(project(cloud[~inliers]), INK, shape)
    return add_points(image, project(cloud[inliers]), TEAL)


if __name__ == "__main__":
    description = "Draw the README paz.pointcloud and paz.plane figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="backend_pointcloud.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    image = draw_pointcloud_figure(key, args.height, args.width)
    paz.image.write(args.output, image)
