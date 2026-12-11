import argparse

import jax
import jax.numpy as jp
import paz

from style import TEAL, CORAL, DANDELION, downsample

# The PAZ logo built like the JAX logo: unit cubes seen in an isometric
# view rolled so that the x edges run horizontally. The P lies flat like
# the J and the Z stands upright like the X. The A owns a crossbar on the
# bowl's bottom row, a falling column and at most a foot cube; its left
# leg is the right wall of the P's bowl, painted yellow. The bowl's top
# row is y = 3 and the P's lowest row sets the bottom of the Z.
P_TALL = ["###", "#.#", "#.#", "###", "#..", "#.."]
P_SHORT = ["###", "#.#", "#.#", "###", "#.."]
CROSSBAR = [(3, 0, 0), (4, 0, 0), (5, 0, 0)]
FOOT = [(2, -1, 0)]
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


def build_logo(P, feet, half_size):
    # A half size below 0.5 opens thin seams that show every cube.
    bottom = 4 - len(P)
    column = [(6, 0, z) for z in range(bottom, 4)]
    P_cells = to_cells(P, 0, bottom)
    letter = build_letter_material
    cells = [(cell, letter(TEAL)) for cell in P_cells]
    cells += [(cell, letter(CORAL)) for cell in build_Z(bottom)]
    yellow = CROSSBAR + column + feet
    cells += [(cell, build_A_material()) for cell in yellow]
    walls = build_walls(P_cells, [cell for cell, _ in cells])
    blocks = [build_block(*cell, half_size) for cell in cells]
    return blocks + [build_plate(run, half_size) for run in split_runs(walls)]


def build_Z(bottom):
    # The Z stands in the plane x = 7: its diagonal is a row along y and
    # its bars step along (y, -z), which the view draws horizontally.
    height = 4 - bottom
    diagonal = [(7, y, bottom) for y in range(height)]
    top = [(7, height - 1 - step, bottom + step) for step in range(1, 4)]
    low = [(7, step, bottom - step) for step in range(1, 3)]
    return diagonal + top[:height - 3] + low


def build_walls(P_cells, occupied):
    # The right faces of the P's bowl that are not covered by a cube.
    walls = []
    right = max(x for x, _, _ in P_cells)
    for x, y, z in P_cells:
        if x == right and (x + 1, y, z) not in occupied:
            walls.append((x, y, z))
    return walls


def to_cells(bitmap, x_start, y_start):
    # Bitmap rows are drawn top first, so the first row has the largest y.
    cells = []
    for row, line in enumerate(bitmap):
        y = y_start + len(bitmap) - 1 - row
        for column, mark in enumerate(line):
            if mark == "#":
                cells.append((x_start + column, y, 0))
    return cells


def split_runs(cells):
    # Consecutive cells of a straight line, one plate per run, since
    # neighbouring plates leave a seam.
    runs = [[cells[0]]]
    for cell in cells[1:]:
        step = sum(abs(a - b) for a, b in zip(cell, runs[-1][-1]))
        if step == 1:
            runs[-1].append(cell)
        else:
            runs.append([cell])
    return runs


def build_plate(cells, half_size):
    # A thin yellow plate lying on the right faces of a run of cubes.
    thickness = 0.002
    normal = jp.array(SIDE, dtype=float)
    low, high = jp.min(jp.array(cells), 0), jp.max(jp.array(cells), 0)
    center = (low + high) / 2.0 + (half_size + thickness) * normal
    half_extent = (high - low) / 2.0 + half_size
    scale = half_extent + (thickness - half_extent) * normal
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
    designs = [(P_TALL, FOOT), (P_SHORT, FOOT), (P_TALL, [])]
    for name, (P, feet) in zip(["1", "2", "3"], designs):
        image = render_logo(build_logo(P, feet, 0.492), args.size, *shape)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
