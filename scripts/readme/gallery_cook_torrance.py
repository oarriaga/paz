import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, GALLERY_SIZE, BORDER
from style import downsample, tile_panels
from gallery_phong_realism import label

# The examples `phong_vs_cook_torrance.py` and `cook_torrance_example.py`
# build their scenes at import time. Here both models shade the same row of
# gold spheres from polished to rough: Phong adds a white plastic highlight
# that only shrinks or spreads, while the Cook-Torrance metal has no diffuse
# term and tints its highlight and reflection with the gold.
SHININESS = [300.0, 80.0, 20.0, 5.0]
ROUGHNESS = [0.08, 0.25, 0.5, 0.85]
REFLECTIVE = [0.25, 0.12, 0.04, 0.0]


def draw_comparison(H, W):
    shape = ((H - BORDER) // 2, W)
    phong = [build_phong(*pair) for pair in zip(SHININESS, REFLECTIVE)]
    metal = [build_metal(*pair) for pair in zip(ROUGHNESS, REFLECTIVE)]
    room = paz.graphics.Material(GROUND, 0.45, 0.35, 0.0)
    phong = render_row(shape, phong, room)
    phong = label(phong, "Phong: shininess 300 -> 5")
    room = paz.graphics.CookTorranceMaterial(GROUND, 0.5, 0.04, 0.9, 0.0)
    metal = render_row(shape, metal, room)
    metal = label(metal, "Cook-Torrance metal: roughness 0.08 -> 0.85")
    return tile_panels(np.stack([phong, metal]), (2, 1))


def render_row(shape, materials, room):
    render_shape = (2 * shape[0], 2 * shape[1])
    intrinsics = paz.graphics.camera.compute_intrinsics(0.36, *render_shape)
    eye, target = jp.array([0.0, 1.5, 7.6]), jp.array([0.0, 0.75, 0.0])
    camera = paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))
    scene = build_scene(materials, room)
    args = render_shape, intrinsics, camera, scene, None
    args += build_light(), (1, 1), 2**12, True, None, 2
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, shape)


def build_light():
    corner, edges = jp.array([1.0, 4.0, 3.0]), 2.5 * jp.eye(3)
    args = jp.full(3, 1.3), corner, edges[0], edges[1], 6, 6
    return paz.graphics.AreaLight(*args, jax.random.key(0))


def build_scene(materials, room):
    floor = paz.graphics.Plane(material=room)
    shift = paz.SE3.translation(jp.array([0.0, 0.0, -2.5]))
    wall = paz.graphics.Plane(shift @ paz.SE3.rotation_x(jp.pi / 2), room)
    spheres = []
    for x, material in zip([-2.1, -0.7, 0.7, 2.1], materials):
        spheres.append(place_sphere(material, x))
    return paz.graphics.Scene([floor, wall] + spheres)


def place_sphere(material, x, radius=0.6):
    shift = paz.SE3.translation(jp.array([x, radius, 0.0]))
    scale = paz.SE3.scaling(jp.full(3, radius))
    return paz.graphics.Sphere(shift @ scale, material)


def build_phong(shininess, reflective):
    args = DANDELION, 0.2, 0.7, 0.8, shininess, reflective
    return paz.graphics.Material(*args)


def build_metal(roughness, reflective):
    args = DANDELION, 0.35, 0.04, roughness, 1.0, reflective
    return paz.graphics.CookTorranceMaterial(*args)


if __name__ == "__main__":
    description = "Draw the README Phong and Cook-Torrance gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_cook_torrance.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_comparison(args.height, args.width))
