import argparse

import jax
import jax.numpy as jp
import paz

from style import GROUND, DANDELION, TEAL, CORAL, GALLERY_SIZE
from style import downsample
from hero import build_ground, rest_on_ground


def render_patterns(H, W):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.56, *shape)
    camera = paz.SE3.view_transform(*build_camera())
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-6.0, 12.0, 10.0]))
    args = shape, intrinsics, camera, build_scene(), None, light, (1, 1)
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args, 2**12, True))()
    return downsample(image, (H, W))


def build_scene():
    material = paz.graphics.Material(jp.zeros(3), 0.85, 0.15, 0.1, 40.0)
    pattern = paz.graphics.SphericalPattern(build_checker(TEAL, 8, 16))
    pose = rest_on_ground(-2.4, 0.0, jp.full(3, 1.0))
    sphere = paz.graphics.Sphere(pose, material, pattern)
    scaling = paz.SE3.scaling(jp.full(3, 3.0))
    pattern = paz.graphics.CylindricalPattern(build_checker(CORAL, 6, 6))
    pattern = pattern._replace(transform=scaling)
    pose = rest_on_ground(0.0, -0.8, jp.array([0.8, 1.0, 0.8]))
    cylinder = paz.graphics.Cylinder(pose, material, pattern)
    pattern = paz.graphics.CylindricalPattern(build_checker(DANDELION, 8, 8))
    pattern = pattern._replace(transform=paz.SE3.scaling(jp.full(3, 4.0)))
    pose = rest_on_ground(2.3, 0.0, jp.full(3, 0.75))
    cube = paz.graphics.Cube(pose @ paz.SE3.rotation_y(0.6), material, pattern)
    return paz.graphics.Scene([build_ground(), sphere, cylinder, cube])


def build_checker(color, rows, columns):
    checker = jp.indices((rows, columns)).sum(axis=0) % 2
    checker = jp.kron(checker, jp.ones((32, 32)))[..., None]
    return checker * color + (1.0 - checker) * GROUND


def build_camera():
    eye = jp.array([0.0, 4.5, 10.0])
    target = jp.array([0.0, 0.9, 0.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


if __name__ == "__main__":
    description = "Draw the README texture pattern gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_patterns.png")
    args = parser.parse_args()
    paz.image.write(args.output, render_patterns(args.height, args.width))
