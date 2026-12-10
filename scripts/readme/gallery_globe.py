import argparse

import jax
import jax.numpy as jp
import paz
from paz import SE3

from style import DANDELION, INK, GALLERY_SIZE, downsample
from hero import build_ground, build_wall

# The example `globe.py` builds its desk globe at import time from texture
# files that are not shipped, so a simpler stand is built here in plain
# materials. The globe takes NASA's Blue Marble (public domain), a 3840
# pixel wide copy from Wikimedia Commons:
# https://commons.wikimedia.org/wiki/File:Land_shallow_topo_2048.jpg
TILT = SE3.rotation_z(-jp.deg2rad(23.5))
CENTER = jp.array([0.0, 1.62, 0.0])
ARC_RADIUS = 1.15


def render_globe(H, W, earth_path):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.64, *shape)
    camera = SE3.view_transform(*build_camera())
    scene = build_scene(load_earth(earth_path))
    args = shape, intrinsics, camera, scene, None, build_light(), (1, 1)
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args, 2**12, True))()
    return downsample(image, (H, W))


def load_earth(path):
    # The Blue Marble oceans are near black at this size, so they are
    # mixed toward a lighter sea blue.
    earth = paz.image.normalize(paz.image.load(path)) ** 0.8
    is_ocean = earth[..., 2:] > earth[..., :1] + 0.05
    sea = 0.55 * earth + 0.45 * jp.array([0.3, 0.55, 0.85])
    return jp.where(is_ocean, sea, earth)


def build_camera():
    eye = jp.array([1.2, 2.7, 5.4])
    target = jp.array([0.0, 1.35, 0.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_light():
    corner = jp.array([-3.0, 6.0, 6.0])
    edges = 3.0 * jp.eye(3)
    args = jp.full(3, 0.9), corner, edges[0], edges[1], 8, 8
    return paz.graphics.AreaLight(*args, jax.random.key(0))


def build_scene(earth):
    gold = paz.graphics.Material(DANDELION, 0.35, 0.6, 0.6, 80.0)
    stand = [build_foot(), build_stem(gold), build_arc(gold)]
    stand += [build_pivot(1.0, gold), build_pivot(-1.0, gold)]
    nodes = [build_ground(), build_wall(), build_earth(earth)]
    return paz.graphics.Scene(nodes + stand)


def build_earth(earth):
    material = paz.graphics.Material(jp.zeros(3), 0.6, 0.8, 0.1, 40.0)
    rotation = SE3.invert(TILT) @ SE3.rotation_y(jp.deg2rad(-10.0))
    pattern = paz.graphics.SphericalPattern(earth[:, ::-1], rotation)
    pose = SE3.translation(CENTER) @ SE3.scaling(jp.full(3, 1.05))
    return paz.graphics.Sphere(pose, material, pattern)


def build_foot():
    material = paz.graphics.Material(INK, 0.35, 0.7, 0.4, 60.0)
    shift = SE3.translation(jp.array([0.0, 0.06, 0.0]))
    pose = shift @ SE3.scaling(jp.array([0.75, 0.06, 0.75]))
    return paz.graphics.Cylinder(pose, material)


def build_stem(material):
    top = CENTER[1] - ARC_RADIUS
    shift = SE3.translation(jp.array([0.0, top / 2.0, 0.0]))
    pose = shift @ SE3.scaling(jp.array([0.06, top / 2.0, 0.06]))
    return paz.graphics.Cylinder(pose, material)


def build_arc(material, num_segments=48):
    length = jp.pi * ARC_RADIUS / num_segments
    scale = SE3.scaling(jp.array([0.035, 0.6 * length, 0.035]))
    segments = []
    for segment_arg in range(num_segments + 1):
        angle = jp.pi * segment_arg / num_segments - jp.pi / 2.0
        position = ARC_RADIUS * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
        rotation = SE3.rotation_z(angle)
        segment = SE3.translation(position) @ rotation @ scale
        segments.append(paz.graphics.Cylinder(segment, material))
    return paz.graphics.Group(segments, SE3.translation(CENTER) @ TILT)


def build_pivot(side, material):
    position = jp.array([0.0, side * ARC_RADIUS, 0.0])
    pose = SE3.translation(position) @ SE3.scaling(jp.full(3, 0.06))
    sphere = paz.graphics.Sphere(pose, material)
    return paz.graphics.Group([sphere], SE3.translation(CENTER) @ TILT)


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
