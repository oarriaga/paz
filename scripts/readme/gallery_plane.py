# Repeats the fit of `examples/plane_detection/demo.py`, which runs at import
# time and so cannot be imported.
import argparse

import jax
import jax.numpy as jp
import paz
from paz.datasets import fewsol

from style import DANDELION, TEAL, GALLERY_SIZE, downsample


def draw_plane(H, W, concept, shot_arg, alpha, check_size):
    shot = fewsol.load(concept)[shot_arg]
    intrinsics = fewsol.get_intrinsics()
    pointcloud = paz.pointcloud.from_depth(shot.depth, intrinsics)
    cv_to_gl = jp.diag(jp.array([1.0, -1.0, -1.0, 1.0]))
    pointcloud = paz.algebra.transform_points(cv_to_gl, pointcloud)
    pointcloud = paz.pointcloud.bound(pointcloud, 1.0)
    normal, _, centroid = paz.plane.fit_student_t(pointcloud)
    world_up = jax.nn.one_hot(1, 3)
    plane_to_world = paz.plane.build_plane_to_world(world_up, normal, centroid)
    shape = shot.image.shape[:2]
    plane_args = (plane_to_world, shape, intrinsics, check_size)
    color, depth = render_plane(*plane_args)
    is_floor = shot.depth[..., 0] > (depth - 0.01)
    weights = alpha * ((depth > 0.0) & is_floor)[..., None]
    image = paz.image.normalize(shot.image)
    image = (1.0 - weights) * image + weights * color
    return downsample(image, (H, W))


def render_plane(plane_to_world, shape, intrinsics, check_size):
    checks = jp.array([[TEAL, DANDELION], [DANDELION, TEAL]])
    scaling = paz.SE3.scaling(2.0 * check_size)
    pattern = paz.graphics.PlanarPattern(checks, scaling)
    material = paz.graphics.Material(jp.zeros(3), 1.0, 0.0, 0.0)
    plane = paz.graphics.Plane(plane_to_world, material, pattern)
    scene = paz.graphics.Scene([plane])
    light = paz.graphics.PointLight(jp.ones(3), jp.ones(3))
    args = shape, intrinsics, jp.eye(4), scene, None, light, (1, 1), 4096
    return jax.jit(paz.lock(paz.graphics.render, *args))()


if __name__ == "__main__":
    description = "Draw the README plane detection gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--concept", type=int, default=1)
    parser.add_argument("--shot", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--check_size", type=float, default=0.05)
    parser.add_argument("--output", default="gallery_plane.png")
    args = parser.parse_args()
    draw_args = (args.concept, args.shot, args.alpha, args.check_size)
    image = draw_plane(args.height, args.width, *draw_args)
    paz.image.write(args.output, image)
