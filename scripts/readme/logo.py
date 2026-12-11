import argparse

import jax
import jax.numpy as jp
import paz

from style import GROUND, TEAL, CORAL, downsample

# A PAZ logo as one two-tone tile seen from above: P and Z are raised on
# its top face and the A is cut through it, so the A has no colour of its
# own and its legs are the side walls of the cut, teal on the P half and
# coral on the Z half.
P = ["XXXX", "X..X", "XXXX", "X...", "X..."]
A = [".XX.", "X..X", "XXXX", "X..X", "X..X"]
Z = ["XXXX", "...X", "..X.", ".X..", "XXXX"]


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
    # A distant light gives each face one flat tone: light tops, middle
    # fronts and dark right faces.
    position = 1000.0 * paz.algebra.normalize(jp.array([0.3, 1.0, 0.7]))
    return paz.graphics.PointLight(jp.ones(3), position)


def build_plaque():
    # Letters are laid out on the tile with rows running away from the
    # viewer, so the top row of each letter is the farthest.
    gap, margin = 1, 1
    A_start = margin + len(P[0]) + gap
    Z_start = A_start + len(A[0]) + gap
    width, depth = Z_start + len(Z[0]) + margin, len(P) + 2 * margin
    hole = set(to_cells(A, A_start, margin))
    middle = A_start + len(A[0]) / 2.0
    blocks = []
    for x in range(width):
        for z in range(depth):
            if (x, z) not in hole:
                color = TEAL if x < middle else CORAL
                blocks.append(build_block((x, 0, z), color))
    for x, z in to_cells(P, margin, margin) + to_cells(Z, Z_start, margin):
        blocks.append(build_block((x, 1, z), GROUND))
    return blocks


def to_cells(bitmap, x_start, z_start):
    cells = []
    for row, line in enumerate(bitmap):
        for column, mark in enumerate(line):
            if mark == "X":
                cells.append((x_start + column, z_start + row))
    return cells


def build_block(position, color):
    shift = paz.SE3.translation(jp.array(position, dtype=float))
    pose = shift @ paz.SE3.scaling(jp.full(3, 0.5))
    material = paz.graphics.Material(color, 0.25, 0.85, 0.0, 1.0)
    return paz.graphics.Cube(pose, material)


if __name__ == "__main__":
    description = "Render the PAZ logo drafts"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--directory", default=".")
    args = parser.parse_args()
    shape = (args.height, args.width)
    blocks = build_plaque()
    views = [("1", 65.0, 18.0), ("2", 55.0, 0.0)]
    for name, elevation, azimuth in views:
        angles = jp.deg2rad(elevation), jp.deg2rad(azimuth)
        image = render_logo(blocks, *angles, 13.0, *shape)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
