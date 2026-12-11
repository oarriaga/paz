import argparse

import jax
import jax.numpy as jp
import paz

from style import TEAL, CORAL, DANDELION, downsample

# The PAZ logo built like the JAX logo: unit cubes seen in an isometric
# view rolled so that the x edges run horizontally, each face coloured on
# its own. The P lies flat like the J, the Z stands upright like the X
# and the A is a yellow crossbar and falling column. The A's left leg is
# a row of yellow walls on the cubes to its left: the P's bowl when the
# A sits between P and Z, the Z's diagonal when it sits right of the Z.
P = ["###", "#.#", "#.#", "###", "#..", "#.."]
SIDE = (1, 0, 0)
VIEW = (1.0, -1.0, 1.0)


def render_logo(blocks, size, H, W):
    shape = (2 * H, 2 * W)
    # Far enough to look orthographic, yet inside the tracer's FARAWAY.
    distance = 800.0
    y_FOV = 2.0 * jp.arctan(size / (2.0 * distance))
    intrinsics = paz.graphics.camera.compute_intrinsics(y_FOV, *shape)
    camera = build_camera(distance, jp.zeros(3))
    camera = build_camera(distance, compute_center(blocks, camera))
    args = shape, intrinsics, camera, paz.graphics.Scene(blocks), None
    args += build_lights(), (1, 1), 2**12
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def compute_center(blocks, camera):
    # The middle of the blocks on screen, so the margins come out even.
    positions = jp.stack([block.transform[:3, 3] for block in blocks])
    screen = positions @ camera[:2, :3].T
    middle = (jp.min(screen, axis=0) + jp.max(screen, axis=0)) / 2.0
    return middle @ camera[:2, :3]


def build_camera(distance, target):
    # Looking down the cube diagonal with this up vector draws the x axis
    # horizontally and the y and z axes at 60 and 120 degrees.
    eye = target + distance * paz.algebra.normalize(jp.array(VIEW))
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 1.0]))


def build_lights():
    # The first light shades the right faces fully and the fronts less.
    # The second sits at the mirror of the eye about the top faces, so its
    # sharp highlight whitens only the tops.
    side = paz.algebra.normalize(jp.array([0.923, -0.29, -0.25]))
    top = paz.algebra.normalize(jp.array([-1.0, 1.0, 1.0]))
    side_light = paz.graphics.PointLight(jp.ones(3), 1000.0 * side)
    top_light = paz.graphics.PointLight(jp.full(3, 0.3), 1000.0 * top)
    return [side_light, top_light]


def build_logo(P_cells, Z_cells, A_cells, wall_cells, half_size):
    # A half size below 0.5 opens thin seams that show every cube. The
    # yellow cubes win where they share a cell with the Z.
    letter = build_letter_material
    Z_cells = [cell for cell in Z_cells if cell not in A_cells]
    cells = [(cell, letter(TEAL)) for cell in P_cells]
    cells += [(cell, letter(CORAL)) for cell in Z_cells]
    cells += [(cell, build_A_material()) for cell in A_cells]
    occupied = [cell for cell, _ in cells]
    blocks = [build_block(*cell, half_size) for cell in cells]
    for cell in wall_cells:
        if add(cell, SIDE) not in occupied:
            blocks.append(build_plate(cell, SIDE, half_size))
    return blocks


def build_Z(x, top_length):
    # The Z stands in the plane x: its diagonal is a row along y and its
    # bars step along (y, -z), which the view draws horizontally.
    diagonal = build_diagonal(x)
    top = [(x, 5 - step, step - 2) for step in range(1, top_length)]
    low = [(x, step, -2 - step) for step in range(1, 3)]
    return diagonal + top + low


def build_diagonal(x):
    return [(x, y, -2) for y in range(6)]


def build_A_on_P(feet):
    # Crossbar on the bowl's bottom row, a column at the JAX distance and
    # a foot hanging from the crossbar; the left leg is the P's bowl wall.
    column = [(6, 0, z) for z in range(-2, 4)]
    return [(3, 0, 0), (4, 0, 0), (5, 0, 0)] + column + feet


def build_A_on_Z(x):
    # The same A to the right of a Z in the plane x, whose diagonal walls
    # are its left leg.
    crossbar = [(x + step, 2, -2) for step in range(1, 4)]
    return crossbar + [(x + 4, 2, z) for z in range(-4, 2)]


def build_bowl_walls(P_cells):
    # The right column of the P, whose free right faces turn yellow.
    right = max(x for x, _, _ in P_cells)
    return [cell for cell in P_cells if cell[0] == right]


def to_cells(bitmap, shift):
    # Bitmap rows are drawn top first; the bowl's top row lands on y = 3.
    cells = []
    for row, line in enumerate(bitmap):
        y = 3 - row
        for column, mark in enumerate(line):
            if mark == "#":
                cells.append(add((column, y, 0), shift))
    return cells


def add(cell, offset):
    return tuple(a + b for a, b in zip(cell, offset))


def build_plate(cell, normal, half_size):
    # A thin yellow plate lying on one face of a cube.
    thickness = 0.002
    normal = jp.array(normal, dtype=float)
    center = jp.array(cell, dtype=float) + (half_size + thickness) * normal
    scale = half_size + (thickness - half_size) * jp.abs(normal)
    pose = paz.SE3.translation(center) @ paz.SE3.scaling(scale)
    return paz.graphics.Cube(pose, build_A_material())


def build_block(position, material, half_size):
    shift = paz.SE3.translation(jp.array(position, dtype=float))
    pose = shift @ paz.SE3.scaling(jp.full(3, half_size))
    return paz.graphics.Cube(pose, material)


def build_letter_material(color):
    # Tops 0.55 color + 0.45 white, right faces color, fronts 0.62 color.
    return paz.graphics.Material(color, 0.343, 0.6, 1.5, 300.0)


def build_A_material():
    # Softer contrast so the yellow walls stay bright.
    return paz.graphics.Material(DANDELION, 0.485, 0.4, 1.0, 300.0)


if __name__ == "__main__":
    description = "Render the PAZ logo"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--size", type=float, default=6.5)
    parser.add_argument("--directory", default=".")
    args = parser.parse_args()
    shape = (args.height, args.width)
    # Designs 2: the A between P and Z, its column in front of the Z's
    # diagonal and a foot of two or one cubes. Designs 3: the A right of
    # the Z, which touches the P; moving the P along the view direction
    # keeps its picture but lets it touch a Z one cube further right.
    P_cells = to_cells(P, (0, 0, 0))
    moved_P = to_cells(P, (1, -1, 1))
    walls = build_bowl_walls(P_cells)
    long_foot = build_A_on_P([(3, -1, 0), (3, -2, 0)])
    short_foot = build_A_on_P([(3, -1, 0)])
    designs = {
        "2a": (P_cells, build_Z(5, 4), long_foot, walls),
        "2b": (P_cells, build_Z(5, 4), short_foot, walls),
        "3a": (moved_P, build_Z(4, 4), build_A_on_Z(4), build_diagonal(4)),
        "3b": (P_cells, build_Z(3, 3), build_A_on_Z(3), build_diagonal(3)),
    }
    for name, design in designs.items():
        image = render_logo(build_logo(*design, 0.492), args.size, *shape)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
