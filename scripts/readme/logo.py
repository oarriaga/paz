import argparse

import jax
import jax.numpy as jp
import paz

from style import DANDELION, TEAL, CORAL, downsample
from hero import build_ground, build_matte

# Three drafts of a PAZ wordmark built from rendered solids: voxel cubes,
# tubes with round joints, and flat extruded strokes.
COLORS = [TEAL, CORAL, DANDELION]
BITMAPS = [["XXXX.", "X...X", "X...X", "XXXX.", "X....", "X....", "X...."],
           [".XXX.", "X...X", "X...X", "XXXXX", "X...X", "X...X", "X...X"],
           ["XXXXX", "....X", "...X.", "..X..", ".X...", "X....", "XXXXX"]]
STROKES = [[(0, 0), (0, 6), (2.6, 6), (3.6, 5), (3.6, 4), (2.6, 3), (0, 3)],
           [(0, 0), (2, 6), (4, 0)], [(0.75, 2.2), (3.25, 2.2)],
           [(0, 6), (4, 6), (0, 0), (4, 0)]]
STROKE_LETTERS = [0, 1, 1, 2]


def render_logo(shapes, H, W):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.25, *shape)
    target = jp.array([8.75, 3.4, 0.0])
    eye = target + jp.array([3.0, 14.0, 38.0])
    camera = paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))
    scene = paz.graphics.Scene([build_ground()] + shapes)
    args = shape, intrinsics, camera, scene, None, build_light(), (1, 1)
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args, 2**12, True))()
    return downsample(image, (H, W))


def build_light():
    corner, edges = jp.array([2.0, 30.0, 8.0]), 6.0 * jp.eye(3)
    args = jp.full(3, 0.8), corner, edges[0], edges[2], 6, 6
    return paz.graphics.AreaLight(*args, jax.random.key(0))


def build_voxels():
    cubes = []
    for letter, bitmap in enumerate(BITMAPS):
        for row, line in enumerate(bitmap):
            for column, mark in enumerate(line):
                if mark == "X":
                    x = 6.0 * letter + column + 0.5
                    cubes.append(build_voxel(x, 6.5 - row, letter))
    return cubes


def build_voxel(x, y, letter):
    shift = paz.SE3.translation(jp.array([x, y, 0.0]))
    pose = shift @ paz.SE3.scaling(jp.full(3, 0.46))
    return paz.graphics.Cube(pose, build_matte(COLORS[letter]))


def build_tubes():
    shapes = []
    for points, letter in zip(STROKES, STROKE_LETTERS):
        material = paz.graphics.Material(COLORS[letter], 0.35, 0.6, 0.6)
        points = to_points(points, letter, 0.75)
        for start, end in zip(points[:-1], points[1:]):
            shapes.append(build_tube(start, end, material))
        for point in points:
            shapes.append(build_joint(point, material))
    return shapes


def build_blocks():
    shapes = []
    for points, letter in zip(STROKES, STROKE_LETTERS):
        material = build_matte(COLORS[letter])
        points = to_points(points, letter, 0.5)
        for start, end in zip(points[:-1], points[1:]):
            shapes.append(build_block(start, end, material))
        for point in points:
            shapes.append(build_round_joint(point, material))
    return shapes


def to_points(points, letter, lift):
    shift = jp.array([6.0 * letter + 0.5, lift, 0.0])
    return [jp.array([x, y, 0.0]) + shift for x, y in points]


def build_tube(start, end, material, radius=0.42):
    direction, length = paz.algebra.normalize_and_norm(end - start)
    angle = jp.arctan2(direction[1], direction[0]) - jp.pi / 2.0
    shift = paz.SE3.translation((start + end) / 2.0)
    scale = paz.SE3.scaling(jp.array([radius, length / 2.0, radius]))
    pose = shift @ paz.SE3.rotation_z(angle) @ scale
    return paz.graphics.Cylinder(pose, material)


def build_joint(point, material, radius=0.42):
    pose = paz.SE3.translation(point) @ paz.SE3.scaling(jp.full(3, radius))
    return paz.graphics.Sphere(pose, material)


def build_block(start, end, material, half_width=0.5, depth=0.9):
    direction, length = paz.algebra.normalize_and_norm(end - start)
    angle = jp.arctan2(direction[1], direction[0])
    half_length = length / 2.0
    shift = paz.SE3.translation((start + end) / 2.0)
    scale = paz.SE3.scaling(jp.array([half_length, half_width, depth]))
    pose = shift @ paz.SE3.rotation_z(angle) @ scale
    return paz.graphics.Cube(pose, material)


def build_round_joint(point, material, radius=0.5, depth=0.9):
    scale = paz.SE3.scaling(jp.array([radius, depth, radius]))
    pose = paz.SE3.translation(point) @ paz.SE3.rotation_x(jp.pi / 2.0)
    return paz.graphics.Cylinder(pose @ scale, material)


if __name__ == "__main__":
    description = "Render three drafts of the PAZ wordmark"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--directory", default=".")
    args = parser.parse_args()
    drafts = [("a", build_voxels()), ("b", build_tubes())]
    drafts.append(("c", build_blocks()))
    for name, shapes in drafts:
        image = render_logo(shapes, args.height, args.width)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
