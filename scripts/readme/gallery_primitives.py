import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import paz

from style import DANDELION, TEAL, CORAL, INK, GALLERY_SIZE, downsample

examples = Path(__file__).parents[2] / "examples"
sys.path.append(str(examples / "differentiable_shape_rendering"))
from realistic_primitives import build_floor, build_area_light
from realistic_primitives import rest_pose, shape_material, BOUNCES


def render_primitives(H, W):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.7, *shape)
    camera = paz.SE3.view_transform(*build_camera())
    args = shape, intrinsics, camera, build_scene(), None, build_area_light()
    args += (2, 2), 2**12, True, None, BOUNCES
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def build_camera():
    eye = jp.array([-0.6, 6.5, 12.5])
    target = jp.array([0.0, 1.0, 0.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_scene():
    sphere_pose = build_pose(-3.6, 0.3, 1.15)
    sphere = paz.graphics.Sphere(sphere_pose, shape_material(TEAL))
    cylinder_pose = build_pose(-1.2, -0.8, 1.0)
    cylinder = paz.graphics.Cylinder(cylinder_pose, shape_material(INK))
    cone_scale = paz.SE3.scaling(jp.array([1.25, 1.12, 1.25]))
    cone_shift = paz.SE3.translation(jp.array([1.2, 1.12, 0.6]))
    cone_pose = cone_shift @ cone_scale
    cone = paz.graphics.Cone(cone_pose, shape_material(DANDELION))
    cube_pose = build_pose(3.6, -0.5, 1.0) @ paz.SE3.rotation_y(0.5)
    cube = paz.graphics.Cube(cube_pose, shape_material(CORAL))
    return paz.graphics.Scene([build_floor(), sphere, cylinder, cone, cube])


def build_pose(x, z, size):
    return paz.SE3.translation(jp.array([0.0, 0.0, z])) @ rest_pose(x, size)


if __name__ == "__main__":
    description = "Render the README realistic primitives gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_primitives.png")
    args = parser.parse_args()
    paz.image.write(args.output, render_primitives(args.height, args.width))
