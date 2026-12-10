import argparse

import jax
import jax.numpy as jp
import paz
from paz import SE3

from style import DANDELION, INK, GALLERY_SIZE, downsample
from hero import build_ground, build_wall

# The example `globe.py` builds its desk globe at import time from texture
# files that are not shipped, so its base, arc and buttons are rebuilt here
# in plain materials. The globe takes NASA's Blue Marble (public domain),
# a 3840 pixel wide copy from Wikimedia Commons:
# https://commons.wikimedia.org/wiki/File:Land_shallow_topo_2048.jpg
TILT = SE3.rotation_z(-jp.deg2rad(30.0))


def render_globe(H, W, earth_path):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.74, *shape)
    camera = SE3.view_transform(*build_camera())
    scene = build_scene(paz.image.normalize(paz.image.load(earth_path)))
    args = shape, intrinsics, camera, scene, None, build_light(), (1, 1)
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args, 2**12, True))()
    return downsample(image, (H, W))


def build_camera():
    eye = jp.array([1.4, 2.9, 5.2])
    target = jp.array([0.0, 1.45, 0.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_light():
    corner = jp.array([-6.0, 7.0, 4.0])
    edges = 3.0 * jp.eye(3)
    args = jp.ones(3), corner, edges[0], edges[2], 6, 6, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


def build_scene(earth):
    shift = SE3.translation(jp.array([0.0, 1.725, 0.0]))
    gold = paz.graphics.Material(DANDELION, 0.3, 0.6, 0.6, 80.0)
    globe = [build_base(), build_earth(earth), build_arc(gold)]
    globe += [build_button(60.0, gold), build_button(240.0, gold)]
    group = paz.graphics.Group(globe, shift)
    return paz.graphics.Scene([build_ground(), build_wall(), group])


def build_earth(earth):
    material = paz.graphics.Material(jp.zeros(3), 0.3, 0.85, 0.25, 60.0)
    rotation = SE3.invert(TILT) @ SE3.rotation_y(jp.deg2rad(-10.0))
    pattern = paz.graphics.SphericalPattern(earth[:, ::-1], rotation)
    return paz.graphics.Sphere(SE3.scaling(jp.full(3, 1.05)), material, pattern)


def build_base():
    material = paz.graphics.Material(INK, 0.3, 0.7, 0.3, 40.0)
    parts = [(paz.graphics.Cylinder, 0.0, 1.0, 0.05)]
    parts += [(paz.graphics.Cone, 0.25, 0.975, 0.2)]
    parts += [(paz.graphics.Cylinder, 0.15, 0.7, 0.05)]
    parts += [(paz.graphics.Cone, 0.4, 0.675, 0.2)]
    parts += [(paz.graphics.Cylinder, 0.425, 0.2, 0.2)]
    shapes = []
    for build_shape, height, radius, half_height in parts:
        shift = SE3.translation(jp.array([0.0, height, 0.0]))
        scale = SE3.scaling(jp.array([radius, half_height, radius]))
        shapes.append(build_shape(shift @ scale, material))
    shift = SE3.translation(jp.array([0.0, -1.7, 0.0]))
    return paz.graphics.Group(shapes, shift)


def build_arc(material, radius=1.175, num_segments=20):
    scale = SE3.scaling(jp.array([0.06, 0.1, 0.06]))
    segments = []
    for segment_arg in range(num_segments + 1):
        angle = jp.pi * segment_arg / num_segments - jp.pi / 2.0
        position = radius * jp.array([jp.cos(angle), 0.0, jp.sin(angle)])
        rotation = SE3.rotation_y(jp.pi / 2.0 - angle)
        pose = SE3.translation(position) @ rotation @ SE3.rotation_z(jp.pi / 2)
        segments.append(paz.graphics.Cylinder(pose @ scale, material))
    return paz.graphics.Group(segments, TILT @ SE3.rotation_x(jp.pi / 2.0))


def build_button(angle, material, radius=1.1, height=0.075, size=0.05):
    angle = jp.deg2rad(angle)
    direction = jp.array([jp.cos(angle), jp.sin(angle), 0.0])
    scale = SE3.scaling(jp.array([size, height, size]))
    bottom = SE3.translation(radius * direction) @ TILT @ scale
    top = SE3.translation((radius + height) * direction) @ TILT @ scale
    shapes = [paz.graphics.Cylinder(bottom, material)]
    shapes.append(paz.graphics.Sphere(top, material))
    return paz.graphics.Group(shapes)


if __name__ == "__main__":
    description = "Render the README textured globe gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--earth", default="land_shallow_topo_2048.jpg")
    parser.add_argument("--output", default="gallery_globe.png")
    args = parser.parse_args()
    image = render_globe(args.height, args.width, args.earth)
    paz.image.write(args.output, image)
