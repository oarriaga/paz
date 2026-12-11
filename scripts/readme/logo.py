import argparse

import jax
import jax.numpy as jp
import paz

from style import TEAL, CORAL, downsample

# PAZ logo drafts: three equal 4x5 block letters, where the A is built
# from a teal half taken from the P and a coral half taken from the Z.
P = ["tttt", "t..t", "tttt", "t...", "t..."]
A = [".tc.", "t..c", "ttcc", "t..c", "t..c"]
Z = ["cccc", "...c", "..c.", ".c..", "cccc"]
COLORS = {"t": TEAL, "c": CORAL}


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
    # middle fronts and dark right faces.
    position = 1000.0 * paz.algebra.normalize(jp.array([0.3, 1.0, 0.7]))
    return paz.graphics.PointLight(jp.ones(3), position)


def build_row():
    # The letters stand side by side in one plane, one column apart.
    return build_letters([0, 0, 0], 1)


def build_staircase():
    # Each letter stands one step further back and touches the previous
    # one, so the three read as one stepped object.
    return build_letters([1, 0, -1], 0)


def build_letters(depths, gap):
    blocks, offset = [], 0
    for letter, z in zip([P, A, Z], depths):
        for y, x, key in to_cells(letter):
            position = (x + offset, y, z)
            blocks.append(build_block(position, COLORS[key]))
        offset = offset + len(letter[0]) + gap
    return blocks


def to_cells(bitmap):
    cells = []
    for row, line in enumerate(bitmap):
        for column, key in enumerate(line):
            if key != ".":
                cells.append((len(bitmap) - 1 - row, column, key))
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
    row = build_row(), jp.deg2rad(28.0), jp.deg2rad(18.0)
    staircase = build_staircase(), jp.deg2rad(25.0), jp.deg2rad(30.0)
    for name, (blocks, elevation, azimuth) in [("1", row), ("2", staircase)]:
        image = render_logo(blocks, elevation, azimuth, 12.5, *shape)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
