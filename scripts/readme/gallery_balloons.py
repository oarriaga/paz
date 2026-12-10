import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz import SE3

from style import GROUND, DANDELION, TEAL, CORAL, INK, GALLERY_SIZE, BORDER
from style import downsample, tile_panels
from gallery_phong_realism import label

# The examples `balloons.py` and `phong_reflection_model.py` render at
# import time, so their balloon builders are rebuilt here with the README
# palette and a back wall.
TERMS = {"ambient": (0.4, 0.0, 0.0, 0.0), "diffuse": (0.0, 0.8, 0.0, 0.0),
         "specular": (0.0, 0.0, 0.7, 2.0), "total": (0.4, 0.8, 0.7, 2.0)}


def draw_terms(H, W):
    shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    panels = []
    for name, terms in TERMS.items():
        panels.append(label(render_term(shape, terms), name))
    return tile_panels(np.stack(panels), (2, 2))


def render_term(shape, terms):
    render_shape = (2 * shape[0], 2 * shape[1])
    intrinsics = paz.graphics.camera.compute_intrinsics(0.95, *render_shape)
    light = paz.graphics.PointLight(jp.full(3, 0.8), jp.array([5.0, 8.0, 5.0]))
    camera = SE3.view_transform(*build_camera())
    args = render_shape, intrinsics, camera, build_scene(terms), None, light
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args, (1, 1), 2**12))()
    return downsample(image, shape)


def build_camera():
    eye = jp.array([0.0, 3.3, 6.4])
    target = jp.array([-0.12, 2.75, 0.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_scene(terms):
    colors = [CORAL, TEAL, INK, DANDELION, mix(CORAL), mix(TEAL)]
    keys = jax.random.split(jax.random.key(777), 6)
    string = paz.graphics.Material(jp.array([0.85, 0.75, 0.5]), *terms)
    nodes = [build_wall(terms)]
    for key, pose, color in zip(keys, build_poses(), colors):
        material = paz.graphics.Material(color, *terms)
        nodes.append(build_balloon(key, pose, material, string))
    return paz.graphics.Scene(nodes)


def mix(color):
    return 0.6 * color + 0.4 * GROUND


def build_wall(terms):
    shift = SE3.translation(jp.array([0.0, 0.0, -2.0]))
    ambient, diffuse = terms[:2]
    material = paz.graphics.Material(0.8 * GROUND, ambient, diffuse, 0.0)
    return paz.graphics.Plane(shift @ SE3.rotation_x(jp.pi / 2), material)


def build_poses():
    positions = [[0.9, 2.6, -0.5], [-0.5, 2.4, -0.5], [-1.3, 1.8, 0.2]]
    positions += [[-0.7, 1.2, 0.8], [0.8, 1.2, 0.8], [0.0, 0.2, -0.2]]
    angles = [-0.2, 0.2, 0.3, 0.2, -0.25, 0.0]
    poses = []
    for position, angle in zip(positions, angles):
        shift = SE3.translation(jp.array(position))
        poses.append(shift @ SE3.rotation_z(angle))
    return poses


def build_balloon(key, pose, material, string_material):
    ball = build_ball(material, 1.3)
    knot = build_knot(material, 0.15, 0.1, 0.05)
    string = build_string(key, string_material, 14, 0.28, 0.05)
    return paz.graphics.Group([string, ball, knot], pose)


def build_ball(material, stretch):
    scale = SE3.scaling(jp.array([1.0, stretch, 1.0]))
    shift = SE3.translation(jp.array([0.0, stretch, 0.0]))
    return paz.graphics.Sphere(shift @ scale, material)


def build_knot(material, height, width, bottom):
    scale = SE3.scaling(jp.array([width, height / 2.0, width]))
    shift = SE3.translation(jp.array([0.0, bottom - height / 2.0, 0.0]))
    return paz.graphics.Cone(shift @ SE3.rotation_x(jp.pi) @ scale, material)


def build_string(key, material, num_parts, size, noise):
    start, segments, down = jp.zeros(3), [], jp.array([0.0, -1.0, 0.0])
    for part_key in jax.random.split(key, num_parts):
        shake = jax.random.uniform(part_key, (3,), float, -noise, noise)
        direction = paz.algebra.normalize(down + shake.at[1].set(0.0))
        end = start + direction * size
        segments.append(build_segment(start, end, material, 0.015))
        start = end
    return paz.graphics.Group(segments)


def build_segment(start, end, material, thickness):
    up_axis, length = paz.algebra.normalize_and_norm(end - start)
    forward = paz.algebra.normalize(jp.cross(jp.array([1.0, 0, 0]), up_axis))
    rotation = jp.stack([jp.array([1.0, 0, 0]), up_axis, forward], axis=1)
    pose = SE3.to_affine_matrix(rotation, start)
    scale = SE3.scaling(jp.array([thickness, length / 2.0, thickness]))
    shift = SE3.translation(jp.array([0.0, length / 2.0, 0.0]))
    return paz.graphics.Cylinder(pose @ shift @ scale, material)


if __name__ == "__main__":
    description = "Render the README Phong terms gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_balloons.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_terms(args.height, args.width))
