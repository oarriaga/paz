import argparse

import jax
import jax.numpy as jp
import paz

from style import GALLERY_SIZE, downsample

# The examples `cornell_box.py` and `cornell_box_glass.py` build their scene
# at import time, so the same walls and materials are rebuilt here.
WHITE = 0.8 * jp.array([0.73, 0.73, 0.73])
RED = jp.array([0.65, 0.05, 0.05])
GREEN = jp.array([0.12, 0.45, 0.15])
SIZE = 10.0


def render_cornell_box(H, W):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 3.5, *shape)
    args = shape, intrinsics, build_camera_pose(), build_scene(), None
    args += build_ceiling_light(), (2, 2), 2**12, True, None, 5
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def build_camera_pose():
    eye = jp.array([0.0, SIZE / 2, 15.0])
    target = jp.array([0.0, SIZE / 2, 0.0])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


def build_ceiling_light():
    corner = jp.array([-1.5, SIZE - 0.05, -1.5])
    edge_1 = jp.array([3.0, 0.0, 0.0])
    edge_2 = jp.array([0.0, 0.0, 3.0])
    args = jp.full(3, 0.9), corner, edge_1, edge_2, 8, 8, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


def build_scene():
    nodes = build_walls() + [build_lamp(), build_mirror_sphere()]
    nodes += [build_gold_cube()]
    return paz.graphics.Scene(nodes)


def build_walls():
    half = SIZE / 2
    floor = build_wall(jp.zeros(3), paz.SE3.identity(), WHITE)
    ceiling_shift = jp.array([0.0, SIZE, 0.0])
    # Without indirect light the ceiling only sees the ambient term.
    ceiling_args = ceiling_shift, paz.SE3.rotation_x(jp.pi), WHITE, 0.9
    ceiling = build_wall(*ceiling_args)
    back_shift = jp.array([0.0, half, -half])
    back = build_wall(back_shift, paz.SE3.rotation_x(jp.pi / 2), WHITE)
    left_shift = jp.array([-half, half, 0.0])
    left = build_wall(left_shift, paz.SE3.rotation_z(-jp.pi / 2), RED)
    right_shift = jp.array([half, half, 0.0])
    right = build_wall(right_shift, paz.SE3.rotation_z(jp.pi / 2), GREEN)
    return [floor, ceiling, back, left, right]


def build_wall(shift, rotation, color, ambient=0.3):
    material = paz.graphics.Material(color, ambient, 0.9, 0.0, 10.0)
    pose = paz.SE3.translation(shift) @ rotation
    return paz.graphics.Plane(pose, material)


def build_lamp():
    material = paz.graphics.Material(jp.ones(3), 1.0, 0.0, 0.0, 10.0)
    shift = paz.SE3.translation(jp.array([0.0, SIZE, 0.0]))
    pose = shift @ paz.SE3.scaling(jp.array([1.5, 0.02, 1.5]))
    return paz.graphics.Cube(pose, material)


def build_mirror_sphere():
    args = jp.zeros(3), 0.0, 0.8, 1.0, 300.0, 1.0, 0.0, 1.0
    shift = paz.SE3.translation(jp.array([-2.0, 1.8, -1.6]))
    pose = shift @ paz.SE3.scaling(jp.full(3, 1.8))
    return paz.graphics.Sphere(pose, paz.graphics.Material(*args))


def build_gold_cube():
    args = jp.array([1.0, 0.77, 0.34]), 0.25, 0.7, 1.0, 200.0, 0.3, 0.0, 1.0
    shift = paz.SE3.translation(jp.array([2.0, 1.5, 1.0]))
    rotation = paz.SE3.rotation_y(jp.pi / 6)
    pose = shift @ rotation @ paz.SE3.scaling(jp.full(3, 1.5))
    return paz.graphics.Cube(pose, paz.graphics.Material(*args))


if __name__ == "__main__":
    description = "Render the README Cornell box gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_cornell_box.png")
    args = parser.parse_args()
    paz.image.write(args.output, render_cornell_box(args.height, args.width))
