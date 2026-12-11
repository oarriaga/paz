import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, INK, downsample

# Drafts of a PAZ logo where the three letters live on different axes of
# one voxel construction seen in an isometric view.
P = ["XXXX.", "X...X", "X...X", "XXXX.", "X....", "X....", "X...."]
Z = ["XXXXX", "....X", "...X.", "..X..", ".X...", "X....", "XXXXX"]
A = [".XXX.", "X...X", "X...X", "XXXXX", "X...X", "X...X", "X...X"]
# The trip-let needs a square P and a flat topped A to keep every
# projection exact.
P_SQUARE = ["XXXXX", "X...X", "X...X", "XXXXX", "X....", "X....", "X...."]
A_SQUARE = ["XXXXX", "X...X", "XXXXX", "X...X", "X...X"]


def render_isometric(nodes, lights, target, size, H, W):
    shape = (2 * H, 2 * W)
    distance = 400.0
    y_FOV = 2.0 * jp.arctan(size / (2.0 * distance))
    intrinsics = paz.graphics.camera.compute_intrinsics(y_FOV, *shape)
    camera = build_camera(distance, jp.array(target))
    args = shape, intrinsics, camera, paz.graphics.Scene(nodes), None
    args += lights, (1, 1), 2**12, True
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def build_camera(distance, target):
    direction = paz.algebra.normalize(jp.array([1.0, 1.0, 1.0]))
    eye = target + distance * direction
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


def build_sun(direction, intensity=1.0):
    position = 1000.0 * paz.algebra.normalize(jp.array(direction))
    return paz.graphics.PointLight(jp.full(3, intensity), position)


def build_block(position, material, size=0.5):
    shift = paz.SE3.translation(jp.array(position, dtype=float))
    pose = shift @ paz.SE3.scaling(jp.full(3, size))
    return paz.graphics.Cube(pose, material)


def build_flat(color, ambient):
    # The renderer adds the ambient term once per light.
    return paz.graphics.Material(color, ambient, 0.6, 0.0, 1.0)


def to_cells(bitmap):
    cells = []
    for row, line in enumerate(bitmap):
        for column, mark in enumerate(line):
            if mark == "X":
                cells.append((len(bitmap) - 1 - row, column))
    return cells


def build_corner():
    # P stands on the left wall and Z on the right wall of a cube corner,
    # one column away from it. Their top bars run on to the corner as the
    # legs of an A lying on the top plane, with a yellow crossbar.
    blocks = {}
    for y, column in to_cells(P):
        blocks[(0, y, 5 - column)] = TEAL
    for y, column in to_cells(Z):
        blocks[(column + 1, y, 0)] = CORAL
    for step in range(2):
        blocks[(0, 6, step)] = TEAL
        blocks[(step, 6, 0)] = CORAL
    for cell in [(1, 6, 3), (2, 6, 2), (3, 6, 1)]:
        blocks[cell] = DANDELION
    nodes = []
    for cell, color in blocks.items():
        nodes.append(build_block(cell, build_flat(color, 0.45)))
    return nodes, [build_sun([0.35, 1.0, 0.6])]


def build_triplet():
    # One solid whose shadows read P on the left wall, Z on the right wall
    # and A on the floor; each wall is lit only by the light facing it.
    nodes = []
    for x, y, z in np.argwhere(compute_solid()):
        position = (x + 0.5, y + 0.5, z + 0.5)
        nodes.append(build_block(position, build_flat(INK, 0.15)))
    nodes += build_walls()
    lights = [build_sun([0.0, 0.0, 1.0]), build_sun([1.0, 0.0, 0.0])]
    return nodes, lights + [build_sun([0.0, 1.0, 0.0])]


def compute_solid():
    # Indexed as (x, y, z): the left wall sees (y, z) with z growing to
    # the viewer's left, the right wall sees (y, x) and the floor (x, z).
    P_wall = to_mask(P_SQUARE)[:, ::-1]
    Z_wall = to_mask(Z)
    A_floor = to_mask(A_SQUARE[::-1])[:, ::-1]
    solid = P_wall[None, :, :] & Z_wall.T[:, :, None]
    return solid & A_floor[:, None, :]


def to_mask(bitmap):
    mask = np.array([[mark == "X" for mark in line] for line in bitmap])
    return mask[::-1]


def build_walls():
    walls = []
    right = (CORAL, paz.SE3.rotation_x(jp.pi / 2), [0.0, 0.0, -8.0])
    left = (TEAL, paz.SE3.rotation_z(-jp.pi / 2), [-7.0, 0.0, 0.0])
    floor = (DANDELION, paz.SE3.identity(), [0.0, -5.0, 0.0])
    for color, rotation, shift in [right, left, floor]:
        color = 0.7 * color + 0.3 * GROUND
        material = build_flat(color, 0.12)
        pose = paz.SE3.translation(jp.array(shift)) @ rotation
        walls.append(paz.graphics.Plane(pose, material))
    return walls


if __name__ == "__main__":
    description = "Render drafts of the PAZ logo"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--directory", default=".")
    args = parser.parse_args()
    shape = (args.height, args.width)
    drafts = [("1", build_corner(), [2.5, 3.6, 2.5], 11.5)]
    drafts.append(("2", build_triplet(), [-1.0, -0.5, -1.0], 20.0))
    for name, (nodes, lights), target, size in drafts:
        image = render_isometric(nodes, lights, target, size, *shape)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
