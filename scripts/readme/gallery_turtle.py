import argparse

import jax
import jax.numpy as jp
import paz
from paz import SE3

from style import GALLERY_SIZE, downsample
from hero import build_ground

# The example `turtle.py` builds and shows its turtle at import time, so
# its shell pattern and body parts are rebuilt here on the README ground.
SKIN = jp.array([0.9, 0.85, 0.75])
SHELL_COLORS = [[0.05, 0.20, 0.30], [0.25, 0.55, 0.60], [0.25, 0.55, 0.60],
                [0.60, 0.65, 0.75], [0.60, 0.65, 0.75], [0.68, 0.78, 0.73],
                [0.68, 0.78, 0.73], [0.76, 0.72, 0.60]]
RING_RADII = [0.075, 0.14, 0.2, 0.26, 0.32, 0.38, 0.44, 0.85]


def render_turtle(H, W):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.64, *shape)
    camera = SE3.view_transform(*build_camera())
    args = shape, intrinsics, camera, build_scene(), None, build_light()
    args += (1, 1), 2**12, True
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def build_camera():
    eye = jp.array([4.2, 5.6, 6.4])
    target = jp.array([0.0, 0.25, 0.1])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_light():
    corner = jp.array([4.0, 8.0, 4.0])
    edges = 2.0 * jp.eye(3)
    args = jp.full(3, 0.9), corner, edges[0], edges[2], 8, 8
    return paz.graphics.AreaLight(*args, jax.random.key(0))


def build_scene():
    skin = paz.graphics.Material(SKIN, 0.4, 0.8, 0.0, 1.0)
    eye = paz.graphics.Material(jp.full(3, 0.1), 0.1, 0.1, 0.9, 100.0)
    nodes = [build_ground(), build_shell(), build_head(skin)]
    nodes += [build_eye(-0.35, eye), build_eye(0.35, eye), build_tail(skin)]
    flippers = [(-1.7, 1.1, 35), (1.7, 1.1, -35)]
    flippers += [(-1.7, -1.2, 145), (1.7, -1.2, -145)]
    for x, z, angle in flippers:
        nodes.append(build_flipper(x, z, jp.deg2rad(angle), skin))
    return paz.graphics.Scene(nodes)


def build_shell():
    material = paz.graphics.Material(jp.zeros(3), 0.6, 0.8, 0.0, 1.0)
    shift = SE3.translation(jp.array([0.0, 0.5, 0.0]))
    pose = shift @ SE3.scaling(jp.array([1.75, 0.85, 1.75]))
    return paz.graphics.Sphere(pose, material, build_shell_pattern())


def build_shell_pattern():
    y, x = jp.indices((512, 512))
    radius = jp.hypot(x - 256.0, y - 256.0) / 256.0
    edges = jp.array([0.0] + RING_RADII)
    rings = jp.digitize(radius, edges) - 1
    image = jp.array(SHELL_COLORS + [[0.0, 0.0, 0.0]])[rings]
    scale = SE3.scaling(0.5 * jp.array([1.0, 2.0, 1.0]))
    transform = SE3.rotation_x(-jp.pi / 2) @ scale
    return paz.graphics.SphericalPattern(image, transform)


def build_head(material):
    shift = SE3.translation(jp.array([0.0, 0.6, 1.95]))
    return paz.graphics.Sphere(shift @ SE3.scaling(jp.full(3, 0.75)), material)


def build_eye(x, material):
    shift = SE3.translation(jp.array([x, 0.9, 2.5]))
    return paz.graphics.Sphere(shift @ SE3.scaling(jp.full(3, 0.08)), material)


def build_flipper(x, z, angle, material):
    shift = SE3.translation(jp.array([x, 0.1, z]))
    rotation = SE3.rotation_y(angle) @ SE3.rotation_x(jp.deg2rad(-20))
    scale = SE3.scaling(jp.array([0.65, 0.2, 1.0]))
    return paz.graphics.Sphere(shift @ rotation @ scale, material)


def build_tail(material):
    shift = SE3.translation(jp.array([0.0, 0.2, -1.9]))
    scale = SE3.scaling(jp.array([0.2, 0.4, 0.2]))
    pose = shift @ SE3.rotation_x(jp.deg2rad(-90)) @ scale
    return paz.graphics.Cone(pose, material)


if __name__ == "__main__":
    description = "Render the README turtle gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_turtle.png")
    args = parser.parse_args()
    paz.image.write(args.output, render_turtle(args.height, args.width))
