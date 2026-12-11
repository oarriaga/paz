import argparse

import jax
import jax.numpy as jp
import paz

from style import TEAL, CORAL, INK, downsample

# A PAZ logo on the inside of a cube corner seen from above: P stands on
# the left wall and Z on the right wall, and their top bars run on to the
# corner as the two legs of an A that is never drawn as a letter.
P_TALL = ["XXX", "X.X", "XXX", "X..", "X.."]
Z_TALL = ["XXX", "..X", ".X.", "X..", "XXX"]


def render_logo(blocks, elevation, azimuth, size, H, W):
    shape = (2 * H, 2 * W)
    distance = 400.0
    y_FOV = 2.0 * jp.arctan(size / (2.0 * distance))
    intrinsics = paz.graphics.camera.compute_intrinsics(y_FOV, *shape)
    camera = build_camera(distance, elevation, azimuth, jp.zeros(3))
    target = compute_center(blocks, camera)
    camera = build_camera(distance, elevation, azimuth, target)
    args = shape, intrinsics, camera, paz.graphics.Scene(blocks), None
    args += build_sun(), (1, 1), 2**12
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def compute_center(blocks, camera):
    # The middle of the blocks on screen, so the margins come out even.
    positions = jp.stack([block.transform[:3, 3] for block in blocks])
    screen = positions @ camera[:2, :3].T
    middle = (jp.min(screen, axis=0) + jp.max(screen, axis=0)) / 2.0
    return middle @ camera[:2, :3]


def build_camera(distance, elevation, azimuth, target):
    x = jp.cos(elevation) * jp.sin(azimuth)
    z = jp.cos(elevation) * jp.cos(azimuth)
    eye = target + distance * jp.array([x, jp.sin(elevation), z])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


def build_sun():
    # A distant light gives each cube face one flat tone: light tops,
    # middle left faces and dark right faces.
    position = 1000.0 * paz.algebra.normalize(jp.array([0.35, 1.0, 0.6]))
    return paz.graphics.PointLight(jp.ones(3), position)


def build_corner(P, Z, gap, crossbar):
    # The crossbar colors run across the top plane from the P leg to the
    # Z leg, one cell from the corner per color plus one.
    cells = {}
    width, top = len(P[0]), len(P) - 1
    for y, column in to_cells(P):
        cells[(0, y, gap + width - 1 - column)] = TEAL
    for y, column in to_cells(Z):
        cells[(gap + column, y, 0)] = CORAL
    for step in range(1, gap):
        cells[(0, top, step)] = TEAL
        cells[(step, top, 0)] = CORAL
    cells[(0, top, 0)] = INK
    reach = len(crossbar) + 1
    for x, color in enumerate(crossbar, start=1):
        cells[(x, top, reach - x)] = color
    return [build_block(cell, color) for cell, color in cells.items()]


def to_cells(bitmap):
    cells = []
    for row, line in enumerate(bitmap):
        for column, mark in enumerate(line):
            if mark == "X":
                cells.append((len(bitmap) - 1 - row, column))
    return cells


def build_block(position, color):
    shift = paz.SE3.translation(jp.array(position, dtype=float))
    pose = shift @ paz.SE3.scaling(jp.full(3, 0.5))
    material = paz.graphics.Material(color, 0.25, 0.85, 0.0, 1.0)
    return paz.graphics.Cube(pose, material)


if __name__ == "__main__":
    description = "Render the PAZ logo drafts"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--directory", default=".")
    args = parser.parse_args()
    shape = (args.height, args.width)
    ink = build_corner(P_TALL, Z_TALL, 4, [INK, INK, INK])
    split = build_corner(P_TALL, Z_TALL, 4, [TEAL, CORAL])
    drafts = [("1", ink, 11.5), ("2", split, 11.5)]
    for name, blocks, size in drafts:
        image = render_logo(blocks, jp.deg2rad(55.0), jp.pi / 4, size, *shape)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
