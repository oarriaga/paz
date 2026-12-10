import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, GALLERY_SIZE, BORDER
from style import downsample, tile_panels
from gallery_phong_realism import label

# The examples `phong_vs_cook_torrance.py` and `cook_torrance_example.py`
# build their scenes at import time, so the same materials, lights and
# sphere layout are rebuilt here with the README palette. Without an
# environment to reflect, the metals get a back wall, a weak mirror term
# and more ambient light than in the examples, so they keep their color.


def draw_comparison(H, W):
    shape = ((H - BORDER) // 2, W)
    phong = render_scene(shape, build_phong_scene(), build_lights(0.55))
    cook_torrance_scene = build_cook_torrance_scene()
    cook_torrance = render_scene(shape, cook_torrance_scene, build_lights(1.0))
    panels = [label(phong, "Phong"), label(cook_torrance, "Cook-Torrance")]
    return tile_panels(np.stack(panels), (2, 1))


def render_scene(shape, scene, lights):
    render_shape = (2 * shape[0], 2 * shape[1])
    intrinsics = paz.graphics.camera.compute_intrinsics(0.36, *render_shape)
    args = render_shape, intrinsics, build_camera_pose(), scene, None, lights
    args += (1, 1), 2**12, True, None, 3
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, shape)


def build_camera_pose():
    eye = jp.array([0.0, 1.7, 6.2])
    target = jp.array([0.0, 0.8, 0.0])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


def build_lights(scale):
    # An area key light spreads the narrow metal highlights over the sphere.
    corner, edges = jp.array([2.0, 5.0, 3.0]), 2.0 * jp.eye(3)
    args = scale * jp.full(3, 1.2), corner, edges[0], edges[1], 6, 6
    key = paz.graphics.AreaLight(*args, jax.random.key(0))
    fill_position = jp.array([-3.0, 4.0, 2.0])
    fill = paz.graphics.PointLight(scale * jp.full(3, 0.8), fill_position)
    return [key, fill]


def build_phong_scene():
    floor = build_phong(GROUND, 0.05, 0.7, 0.05, 10.0)
    spheres = [build_phong(CORAL, 0.08, 0.85, 0.25, 50.0)]
    spheres.append(build_phong(DANDELION, 0.3, 0.15, 1.0, 50.0))
    spheres.append(build_phong(TEAL, 0.3, 0.18, 0.9, 12.0))
    return build_scene(floor, spheres)


def build_cook_torrance_scene():
    floor = build_dielectric(GROUND, 0.8)
    spheres = [build_dielectric(CORAL, 0.35)]
    spheres += [build_metal(DANDELION, 0.2), build_metal(TEAL, 0.45)]
    return build_scene(floor, spheres)


def build_scene(floor_material, sphere_materials):
    floor_material = floor_material._replace(reflective=0.0)
    floor = paz.graphics.Plane(material=floor_material)
    shift = paz.SE3.translation(jp.array([0.0, 0.0, -3.0]))
    wall_pose = shift @ paz.SE3.rotation_x(jp.pi / 2)
    wall = paz.graphics.Plane(wall_pose, floor_material)
    spheres = [wall]
    for x, material in zip([-1.5, 0.0, 1.5], sphere_materials):
        spheres.append(place_sphere(material, x))
    return paz.graphics.Scene([floor] + spheres)


def place_sphere(material, x, radius=0.6):
    shift = paz.SE3.translation(jp.array([x, radius, 0.0]))
    scale = paz.SE3.scaling(jp.full(3, radius))
    return paz.graphics.Sphere(shift @ scale, material)


def build_phong(color, ambient, diffuse, specular, shininess):
    args = color, ambient, diffuse, specular, shininess, 0.15
    return paz.graphics.Material(*args)


def build_dielectric(color, roughness):
    args = color, 0.1, 0.04, roughness, 0.0, 0.15
    return paz.graphics.CookTorranceMaterial(*args)


def build_metal(color, roughness):
    args = color, 0.3, 0.04, roughness, 1.0, 0.15
    return paz.graphics.CookTorranceMaterial(*args)


if __name__ == "__main__":
    description = "Draw the README Phong and Cook-Torrance gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_cook_torrance.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_comparison(args.height, args.width))
