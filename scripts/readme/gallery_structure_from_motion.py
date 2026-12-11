# Textures are COCO val2017 images 389381, 146489 and 562059, CC BY 2.0.
# Renders views of a small scene with `paz.graphics` and reconstructs its
# points with the pipeline of `examples/structure_from_motion`.
import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, INK, GALLERY_SIZE
from style import load_coco_photo, tile_panels, to_uint8, draw_tag
from hero import rest_on_ground

EXAMPLE = Path(__file__).parents[2] / "examples/structure_from_motion"
sys.path.append(str(EXAMPLE))
import backend
import pipeline


def draw_reconstruction(key, num_views, view, H, W):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.8, H, W)
    views = render_views(build_scene(), intrinsics, num_views, (H, W))
    args = views, np.asarray(intrinsics), key
    reconstruction = pipeline.reconstruct_scene(*args)
    points = np.concatenate(reconstruction.points3D)
    colors = np.concatenate(reconstruction.colors)
    print(f"{len(points)} points from {num_views} views")
    cloud = draw_cloud(points, colors, view, (H, W - W // 3))
    cloud = draw_tag(cloud, "points", (12, 12), to_uint8(INK), 1.0)
    thumbnails = [paz.image.resize(view, (H // 3, W // 3)) for view in views]
    thumbnails = tile_panels(np.stack(thumbnails[::5][:3]), (3, 1))
    thumbnails = paz.image.resize(thumbnails, (H, W // 3))
    return np.concatenate([np.asarray(thumbnails), cloud], axis=1)


def build_scene():
    material = paz.graphics.Material(jp.zeros(3), 0.85, 0.15, 0.0, 40.0)
    # One photograph covers the floor seen by the cameras, without tiling.
    corner = paz.SE3.translation(jp.array([-8.0, 0.0, -8.0]))
    scaling = corner @ paz.SE3.scaling(jp.full(3, 16.0))
    pattern = paz.graphics.PlanarPattern(load_texture(389381), scaling)
    floor = paz.graphics.Plane(material=material, pattern=pattern)
    pose = rest_on_ground(-1.2, 0.0, jp.full(3, 0.8)) @ paz.SE3.rotation_y(0.5)
    pattern = paz.graphics.CylindricalPattern(load_texture(146489))
    cube = paz.graphics.Cube(pose, material, pattern)
    pose = rest_on_ground(1.3, 0.3, jp.full(3, 0.9))
    pattern = paz.graphics.SphericalPattern(load_texture(562059))
    sphere = paz.graphics.Sphere(pose, material, pattern)
    return paz.graphics.Scene([floor, cube, sphere])


def load_texture(image_id):
    return paz.image.normalize(jp.asarray(load_coco_photo(image_id)))


def render_views(scene, intrinsics, num_views, shape):
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-6.0, 12.0, 10.0]))
    args = scene, intrinsics, shape, light
    render = jax.jit(paz.lock(render_view, *args))
    views = []
    for angle in np.linspace(-0.6, 0.6, num_views):
        image = jp.clip(render(build_view(angle)), 0.0, 1.0)
        views.append(np.asarray(paz.image.denormalize(image)))
    return views


def render_view(pose, scene, intrinsics, shape, light):
    args = shape, intrinsics, pose, scene, None, light, (1, 1), 2**12
    return paz.graphics.render(*args)[0]


def build_view(angle):
    # The cameras circle the scene and look down on it from above.
    eye = jp.array([4.0 * np.sin(angle), 3.0, 4.0 * np.cos(angle)])
    target, up = jp.array([0.0, 0.5, 0.0]), jp.array([0.0, 1.0, 0.0])
    return paz.SE3.view_transform(eye, target, up)


def draw_cloud(points, colors, view, shape):
    points, inliers = backend.remove_outliers(points, 3 * np.std(points))
    colors = colors[inliers]
    points = points @ build_rotation(*view).T
    order = np.argsort(-points[:, 2])
    H, W = shape
    low, high = np.percentile(points[:, :2], [3.0, 97.0], axis=0)
    scale = 0.9 * np.min(np.array([W, H]) / (high - low))
    pixels = (points[:, :2] - (low + high) / 2.0) * scale + [W / 2, H / 2]
    canvas = np.full((H, W, 3), to_uint8(GROUND), np.uint8)
    for pixel, color in zip(pixels[order].astype(int), colors[order]):
        canvas = paz.draw.circle(canvas, tuple(pixel), 3, color.tolist())
    return canvas


def build_rotation(pitch, yaw):
    yaw = np.asarray(paz.SO3.rotation_y(yaw))
    return yaw @ np.asarray(paz.SO3.rotation_x(pitch))


if __name__ == "__main__":
    description = "Draw the README structure from motion gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--num_views", type=int, default=12)
    view = (-0.6, 0.7)
    parser.add_argument("--view", type=float, nargs=2, default=view)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="gallery_structure_from_motion.png")
    args = parser.parse_args()
    key = jax.random.PRNGKey(args.seed)
    args = key, args.num_views, args.view, args.height, args.width
    image = draw_reconstruction(*args)
    paz.image.write(parser.parse_args().output, image)
