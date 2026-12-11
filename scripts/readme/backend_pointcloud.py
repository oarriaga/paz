import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, INK, tile_panels, to_uint8
from panels import compute_panel_shape, label
from hero import build_ground
from highlight_tracking import build_colored_objects
from tile_foundation import color_ramp

# paz.graphics cameras look along -z with y up, point clouds from
# paz.pointcloud.from_depth look along +z with y down.
TO_OPENCV = jp.diag(jp.array([1.0, -1.0, -1.0, 1.0]))


def draw_pointcloud_figure(key, H, W):
    grid = (3, 3)
    shape = compute_panel_shape(H, W, grid)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.9, *shape)
    pose = paz.SE3.view_transform(*build_view())
    image, depth = render_scene(shape, intrinsics, pose)
    cloud, colors = build_cloud(image, depth, intrinsics)
    second = paz.SE3.view_transform(*build_second_view())
    view = TO_OPENCV @ second @ paz.SE3.invert(pose) @ TO_OPENCV
    draw = paz.lock(draw_points, view, intrinsics, shape)
    keys = jax.random.split(key, 2)
    sparse = paz.pointcloud.voxel_downsample(cloud, 0.3)
    sparse_colors = colors[find_nearest(sparse, cloud)]
    noisy, noisy_colors = add_outliers(keys[0], cloud, colors)
    kept = paz.pointcloud.remove_outliers(noisy, 2.0)
    kept_colors = noisy_colors[find_kept(noisy, kept)]
    ransac_args = keys[1], cloud, None, 200, 0.05
    _, _, inliers = paz.plane.fit_RANSAC(*ransac_args)
    inliers = np.asarray(inliers)
    plane_colors = np.where(inliers[:, None], (120, 200, 255), colors)
    moved = paz.pointcloud.transform(cloud, view)
    reprojected = paz.pointcloud.to_depth(moved, intrinsics, *shape)
    dense_message = f"from_depth: {len(cloud) // 1000}k points"
    sparse_message = f"voxel_downsample: {len(sparse)}"
    panels = [
        (image, "graphics.render"),
        (colorize_depth(depth), "depth map"),
        (draw(cloud, colors, 1), dense_message),
        (draw(sparse, sparse_colors, 3), sparse_message),
        (draw(noisy, noisy_colors, 1), "outliers added"),
        (draw(kept, kept_colors, 1), "remove_outliers"),
        (draw(cloud, plane_colors, 1), "plane.fit_RANSAC inliers"),
        (draw(cloud[~inliers], colors[~inliers], 1), "off-plane points"),
        (colorize_depth(reprojected), "to_depth (second view)"),
    ]
    panels = [label(panel, message) for panel, message in panels]
    return tile_panels(jp.stack(panels), grid)


def build_view():
    eye, target = jp.array([0.0, 6.0, 7.0]), jp.array([0.1, 0.6, -0.5])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_second_view():
    eye, target = jp.array([8.5, 3.5, 3.0]), jp.array([0.0, 0.3, -1.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def render_scene(shape, intrinsics, pose):
    scene = paz.graphics.Scene([build_ground()] + build_colored_objects())
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-8.0, 12.0, 6.0]))
    args = shape, intrinsics, pose, scene, None, light, (1, 1), 2**12
    image, depth = jax.jit(paz.lock(paz.graphics.render, *args))()
    return paz.image.denormalize(jp.clip(image, 0.0, 1.0)), depth


def build_cloud(image, depth, intrinsics):
    valid = np.asarray((depth > 0.0) & (depth < 14.0)).ravel()
    cloud = paz.pointcloud.from_depth(depth, intrinsics)[valid]
    colors = np.asarray(image).reshape(-1, 3)[valid]
    return cloud, colors


def find_nearest(points, cloud):
    distances = paz.pointcloud.compute_pairwise_squared_distances(points, cloud)
    return np.asarray(jp.argmin(distances, axis=1))


def add_outliers(key, cloud, colors):
    center = jp.mean(cloud, axis=0)
    span = jp.max(cloud, axis=0) - jp.min(cloud, axis=0)
    shape = (len(cloud) // 40, 3)
    outliers = center + span * jax.random.uniform(key, shape, float, -1, 1)
    outlier_colors = np.full(shape, to_uint8(CORAL), np.uint8)
    noisy_colors = np.concatenate([colors, outlier_colors])
    return jp.concatenate([cloud, outliers]), noisy_colors


def find_kept(cloud, kept):
    kept = set(map(tuple, np.asarray(kept).tolist()))
    points = np.asarray(cloud).tolist()
    return np.array([tuple(point) in kept for point in points])


def draw_points(cloud, colors, radius, view, intrinsics, shape):
    moved = np.asarray(paz.pointcloud.transform(cloud, view))
    pixels = paz.pointcloud.to_camera_coordinates(moved, intrinsics)
    pixels = np.round(np.asarray(pixels)).astype(int)
    order = np.argsort(-moved[:, 2])
    image = np.full((*shape, 3), to_uint8(0.6 * INK), np.uint8)
    for pixel, color in zip(pixels[order], np.asarray(colors)[order]):
        image = add_dot(image, pixel, color, radius)
    return image


def add_dot(image, pixel, color, radius):
    H, W = image.shape[:2]
    column, row = pixel
    if (0 <= column < W) and (0 <= row < H):
        rows = slice(max(row - radius + 1, 0), row + radius)
        columns = slice(max(column - radius + 1, 0), column + radius)
        image[rows, columns] = color
    return image


def colorize_depth(depth):
    valid = depth > 0.0
    low = jp.min(jp.where(valid, depth, jp.inf))
    high = jp.max(jp.where(valid & (depth < 14.0), depth, 0.0))
    scaled = jp.clip((depth - low) / (high - low), 0.0, 1.0)
    image = color_ramp(scaled, [DANDELION, CORAL, TEAL, INK])
    image = jp.where(valid[..., None], image, GROUND)
    return paz.image.denormalize(image)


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
