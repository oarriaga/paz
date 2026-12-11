import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, TEAL, INK, GALLERY_SIZE
from style import downsample, to_uint8

# The example `shininess_vs_specular.py` renders one sphere per material at
# import time; the same materials are placed here in one 5 x 5 scene.
SHININESS = [1.0, 4.0, 16.0, 64.0, 256.0]
SPECULAR = [0.2, 0.4, 0.6, 0.8, 1.0]


def draw_sweep(H, W):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.3, *shape)
    light = paz.graphics.PointLight(jp.ones(3), jp.array([30.0, 30.0, 50.0]))
    args = shape, intrinsics, build_camera_pose(), build_scene(), None, light
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args, (1, 1), 2**12))()
    return draw_axes(paz.to_numpy(downsample(image, (H, W))))


def build_camera_pose():
    eye = jp.array([-0.3, -0.25, 21.0])
    target = jp.array([-0.3, -0.25, 0.0])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


def build_scene():
    shift = paz.SE3.translation(jp.array([0.0, 0.0, -1.0]))
    pose = shift @ paz.SE3.rotation_x(jp.pi / 2)
    wall_material = paz.graphics.Material(GROUND, 0.75, 0.25, 0.0)
    wall = paz.graphics.Plane(pose, wall_material)
    spheres = []
    for row, shininess in enumerate(SHININESS):
        for column, specular in enumerate(SPECULAR):
            spheres.append(build_sphere(row, column, specular, shininess))
    return paz.graphics.Scene([wall] + spheres)


def build_sphere(row, column, specular, shininess):
    material = paz.graphics.Material(TEAL, 0.3, 0.7, specular, shininess)
    shift = paz.SE3.translation(jp.array([column - 2.0, row - 2.0, 0.0]))
    pose = shift @ paz.SE3.scaling(jp.full(3, 0.42))
    return paz.graphics.Sphere(pose, material)


def draw_axes(image):
    H, W = image.shape[:2]
    arguments = 0.8, to_uint8(INK), 1
    image = paz.draw.text(image, "specular ->", (W // 2, H - 14), *arguments)
    # Text drawn on the rotated image reads from bottom to top.
    image = np.ascontiguousarray(np.rot90(image, -1))
    image = paz.draw.text(image, "shininess ->", (H // 2 - 70, 48), *arguments)
    return np.rot90(image, 1)


if __name__ == "__main__":
    description = "Render the README shininess and specular gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_shininess.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_sweep(args.height, args.width))
