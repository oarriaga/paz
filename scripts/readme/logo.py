import argparse

import jax
import jax.numpy as jp
import paz

from style import TEAL, CORAL, DANDELION, downsample

# The PAZ logo built like the JAX logo: unit cubes seen in an isometric
# view rolled so that the x edges run horizontally. P and Z lie flat and
# are read on their top faces. The A owns only a crossbar and a falling
# column; its left leg is the right wall of the P's bowl, painted yellow.
P = ["###", "#.#", "#.#", "#.#", "###", "#.."]
Z = ["####..", "...#..", "...#..", "...#..", "...#..", "...###"]
CROSSBAR = [(3, 1, 0), (4, 1, 0), (5, 1, 0)]
COLUMN = [(6, 1, z) for z in range(-1, 4)]
SIDE, FRONT = (1, 0, 0), (0, -1, 0)
VIEW = (1.0, -1.0, 1.0)
# Cubes overlap a little so that the rays leave no seams between them.
HALF = 0.501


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


def build_logo_with_yellow_column():
    cells = build_letters()
    cells += [(cell, build_A_material()) for cell in CROSSBAR + COLUMN]
    walls = build_walls([cell for cell, _ in cells])
    plates = [build_plate(run, SIDE) for run in split_runs(walls)]
    return [build_block(*cell) for cell in cells] + plates


def build_logo_with_coral_column():
    # Closest to JAX, where the falling arm belongs to the X and only its
    # fronts are the A.
    cells = build_letters()
    cells += [(cell, build_A_material()) for cell in CROSSBAR]
    cells += [(cell, build_letter_material(CORAL)) for cell in COLUMN]
    walls = build_walls([cell for cell, _ in cells])
    plates = [build_plate(run, SIDE) for run in split_runs(walls)]
    plates.append(build_plate(COLUMN, FRONT))
    return [build_block(*cell) for cell in cells] + plates


def build_letters():
    P_material = build_letter_material(TEAL)
    Z_material = build_letter_material(CORAL)
    cells = [(cell, P_material) for cell in to_cells(P, 0, -1, 0)]
    return cells + [(cell, Z_material) for cell in to_cells(Z, 4, 0, -1)]


def build_walls(occupied):
    # The right faces of the P's bowl that are not covered by a cube.
    walls = []
    for x, y, z in to_cells(P, 0, -1, 0):
        if x == len(P[0]) - 1 and (x + 1, y, z) not in occupied:
            walls.append((x, y, z))
    return walls


def to_cells(bitmap, x_start, y_start, z):
    # Bitmap rows are drawn top first, so the first row has the largest y.
    cells = []
    for row, line in enumerate(bitmap):
        y = y_start + len(bitmap) - 1 - row
        for column, mark in enumerate(line):
            if mark == "#":
                cells.append((x_start + column, y, z))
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


def build_plate(cells, normal):
    # A thin yellow plate lying on the faces of a run of cubes.
    thickness = 0.002
    normal = jp.array(normal, dtype=float)
    low, high = jp.min(jp.array(cells), 0), jp.max(jp.array(cells), 0)
    center = (low + high) / 2.0 + (HALF + thickness) * normal
    half_size = (high - low) / 2.0 + HALF
    scale = half_size + (thickness - half_size) * jp.abs(normal)
    pose = paz.SE3.translation(center) @ paz.SE3.scaling(scale)
    return paz.graphics.Cube(pose, build_A_material())


def build_block(position, material):
    shift = paz.SE3.translation(jp.array(position, dtype=float))
    pose = shift @ paz.SE3.scaling(jp.full(3, HALF))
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
    builders = [build_logo_with_yellow_column, build_logo_with_coral_column]
    for name, build_logo in zip(["1", "2"], builders):
        image = render_logo(build_logo(), args.size, *shape)
        paz.image.write(f"{args.directory}/logo_{name}.png", image)
