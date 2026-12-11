import argparse

import cv2
import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, TEAL, CORAL, DANDELION, downsample

# The PAZ logo built like the JAX logo: unit cubes seen in an isometric
# view rolled so that the x edges run horizontally, each face coloured on
# its own. The P lies flat like the J, the Z stands upright like the X
# and the A is a yellow crossbar and falling column. The A's left leg is
# a row of yellow walls on the cubes to its left: the P's bowl when the
# A sits between P and Z, the Z's diagonal when it sits right of the Z.
P = ["###", "#.#", "#.#", "###", "#..", "#.."]
P_WIDE = ["###", "#..", "#..", "###", "#..", "#.."]
P_LOWER_RIGHT = ["##.", "#..", "#.#", "###", "#..", "#.."]
P_LOWER_LEFT = ["##.", "#..", "##.", "###", "#..", "#.."]
P_UPPER_LEFT = ["##.", "##.", "#..", "###", "#..", "#.."]
SIDE, TOP, FRONT = (1, 0, 0), (0, 0, 1), (0, -1, 0)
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
    image, depth = jax.jit(paz.lock(paz.graphics.render, *args))()
    # The renderer gives rays that miss a depth of zero.
    hits = jp.repeat((depth > 0.0)[..., None], 3, axis=-1) * 1.0
    return downsample(image, (H, W)), downsample(hits, (H, W))[..., 0]


def compose(image, alpha, background):
    # The tracer blends edges with white; undo that before laying the
    # logo on another ground.
    image, alpha = image / 255.0, alpha[..., None] / 255.0
    color = (image - (1.0 - alpha)) / jp.maximum(alpha, 1e-3)
    blend = color * alpha + jp.array(background) * (1.0 - alpha)
    return paz.image.denormalize(jp.clip(blend, 0.0, 1.0))


def write_transparent(filepath, image, alpha):
    # paz.image.write only takes RGB, so the alpha channel goes to cv2.
    color = compose(image, alpha, (1.0, 1.0, 1.0))
    BGR = paz.to_numpy(paz.image.RGB_to_BGR(color))
    BGRA = np.concatenate([BGR, paz.to_numpy(alpha)[..., None]], -1)
    return cv2.imwrite(filepath, BGRA.astype(np.uint8))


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


def build_logo(design, half_size, P_material, A_material):
    # A half size below 0.5 opens thin seams that show every cube. The
    # yellow cubes win where they share a cell with the Z.
    # Painted faces are (cell, normal, material) plates on single faces.
    P_cells, Z_cells, A_cells, wall_cells, painted = design
    Z_cells = [cell for cell in Z_cells if cell not in A_cells]
    cells = [(cell, P_material) for cell in P_cells]
    cells += [(cell, build_letter_material(CORAL)) for cell in Z_cells]
    cells += [(cell, A_material) for cell in A_cells]
    occupied = [cell for cell, _ in cells]
    blocks = [build_block(*cell, half_size) for cell in cells]
    faces = [(cell, SIDE, A_material) for cell in wall_cells] + painted
    for cell, normal, material in faces:
        if add(cell, normal) not in occupied:
            plate = build_plate(cell, normal, half_size, material)
            blocks.append(plate)
    return blocks


def build_Z(x, top_length, low_length):
    # The Z stands in the plane x: its diagonal is a row along y and its
    # bars step along (y, -z), which the view draws horizontally.
    diagonal = build_diagonal(x)
    top = [(x, 5 - step, step - 2) for step in range(1, top_length)]
    low = [(x, step, -2 - step) for step in range(1, low_length)]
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


def build_folded(crossbar_y, leg_bottom, Z_x, extra_P, P_material):
    # The P and A on one construction: a teal leg is the P's stem and the
    # A's left leg, whose walls inside the A's counter stay yellow; the
    # crossbar's tops, the apex top and the column's fronts above the
    # crossbar are teal and outline the P's bowl.
    leg = [(2, y, 0) for y in range(leg_bottom, 4)]
    crossbar = [(x, crossbar_y, 0) for x in range(3, 6)]
    heights = range(-2 - crossbar_y, 4 - crossbar_y)
    column = [(6, crossbar_y, z) for z in heights]
    inner = [cell for cell in leg if cell[1] > crossbar_y]
    painted = [(cell, TOP, P_material) for cell in crossbar + column[-1:]]
    for cell in column:
        if cell[2] >= 1:
            painted.append((cell, FRONT, P_material))
    Z_cells = build_Z(Z_x, 4, 4)
    return (leg + extra_P, Z_cells, crossbar + column, inner, painted)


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


def build_plate(cell, normal, half_size, material):
    # A thin plate lying on one face of a cube.
    thickness = 0.002
    normal = jp.array(normal, dtype=float)
    center = jp.array(cell, dtype=float) + (half_size + thickness) * normal
    scale = half_size + (thickness - half_size) * jp.abs(normal)
    pose = paz.SE3.translation(center) @ paz.SE3.scaling(scale)
    return paz.graphics.Cube(pose, material)


def build_block(position, material, half_size):
    shift = paz.SE3.translation(jp.array(position, dtype=float))
    pose = shift @ paz.SE3.scaling(jp.full(3, half_size))
    return paz.graphics.Cube(pose, material)


def build_letter_material(color):
    # Tops 0.55 color + 0.45 white, right faces color, fronts 0.62 color.
    return paz.graphics.Material(color, 0.343, 0.6, 1.5, 300.0)


def build_dark_ground_P_material():
    # On a dark ground the teal fronts rise from 0.62 to 0.75 of the color
    # so they stay visible; the right faces keep the full color.
    return paz.graphics.Material(TEAL, 0.488, 0.395, 1.2, 300.0)


if __name__ == "__main__":
    description = "Render the PAZ logo"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--size", type=float, default=6.5)
    parser.add_argument("--directory", default=".")
    args = parser.parse_args()
    shape = (args.height, args.width)
    directory = args.directory
    # Designs 2: the A between P and Z, its column in front of the Z's
    # diagonal and a foot of two or one cubes. Designs 3: the A right of
    # the Z. In 3f the P has no right column and lies in the Z's layer,
    # so its top bar and bowl bottom meet the Z's diagonal face to face
    # and the diagonal closes the P's hole, two cells from the P's stem.
    # The Z's top bar would hide the P's, so 3f_1 and 3f_2 drop it; 3f_3
    # keeps all three cubes and paints the top of the leftmost one teal,
    # which leaves two teal tops for the P and coral fronts and two coral
    # tops for the Z. The diagonal's tops beside the hole turn teal; in
    # 3f_2 the fronts of the P's top bar over the hole turn coral, so the
    # top bar is shared by the two letters.
    # The 3g P bitmaps shrink the P's hole of 3f_3 by moving the right
    # cube of the P's top bar, which the Z's top bar hides anyway, into a
    # corner of the hole.
    # 3h recolours 3f_1: the P's top-bar tops right of the stem turn coral
    # and, with the diagonal's top, make the Z's top bar.
    P_cells = to_cells(P, (0, 0, 0))
    in_Z_layer = (0, 2, -2)
    P_open = to_cells(P_WIDE, in_Z_layer)
    P_lower_right = to_cells(P_LOWER_RIGHT, in_Z_layer)
    P_lower_left = to_cells(P_LOWER_LEFT, in_Z_layer)
    P_upper_left = to_cells(P_UPPER_LEFT, in_Z_layer)
    walls = build_bowl_walls(P_cells)
    short_foot = build_A_on_P([(3, -1, 0)])
    straight_foot = build_A_on_P([(2, -1, 0), (2, -2, 0)])
    A_right = build_A_on_Z(3)
    seam, P_material = 0.494, build_letter_material(TEAL)
    A_material = build_letter_material(DANDELION)
    coral = build_letter_material(CORAL)
    hole_side = [(cell, TOP, P_material) for cell in [(3, 3, -2), (3, 4, -2)]]
    shared_bar = [(cell, FRONT, coral) for cell in [(1, 5, -2), (2, 5, -2)]]
    corner_top = [((3, 3, 0), TOP, P_material)]
    coral_bar = [(cell, TOP, coral) for cell in [(1, 5, -2), (2, 5, -2)]]
    Z_short, Z_full = build_Z(3, 1, 4), build_Z(3, 3, 4)
    joined = {
        "3f_1": (P_open, Z_short, hole_side),
        "3f_1_plain": (P_open, Z_short, []),
        "3f_2": (P_open, Z_short, hole_side + shared_bar),
        "3f_2_plain": (P_open, Z_short, []),
        "3f_3": (P_open, Z_full, hole_side + corner_top),
        "3f_3_plain": (P_open, Z_full, []),
        "3g_1": (P_lower_right, Z_full, []),
        "3g_2": (P_lower_left, Z_full, []),
        "3g_3": (P_upper_left, Z_full, []),
        "3h_1": (P_open, Z_short, coral_bar + hole_side),
        "3h_2": (P_open, Z_short, coral_bar + hole_side + shared_bar),
    }
    for name, (P_letter, Z_letter, painted) in joined.items():
        diagonal = build_diagonal(3)
        design = (P_letter, Z_letter, A_right, diagonal, painted)
        blocks = build_logo(design, seam, P_material, A_material)
        image, _ = render_logo(blocks, args.size, *shape)
        paz.image.write(f"{directory}/logo_{name}.png", image)
    # The refined pair at twice the size on several grounds; on the dark
    # ground the P gets lighter fronts.
    beauty = {
        "2a": (P_cells, build_Z(5, 4, 4), straight_foot, walls, []),
        "2b": (P_cells, build_Z(5, 4, 4), short_foot, walls, []),
    }
    large = (2 * args.height, 2 * args.width)
    dark = (0.051, 0.067, 0.09)
    for name, design in beauty.items():
        path = f"{directory}/logo_{name}_beauty"
        blocks = build_logo(design, seam, P_material, A_material)
        image, alpha = render_logo(blocks, args.size, *large)
        paz.image.write(f"{path}.png", image)
        write_transparent(f"{path}_transparent.png", image, alpha)
        light_image = compose(image, alpha, GROUND)
        paz.image.write(f"{path}_light.png", light_image)
        dark_P = build_dark_ground_P_material()
        blocks = build_logo(design, seam, dark_P, A_material)
        image, alpha = render_logo(blocks, args.size, *large)
        paz.image.write(f"{path}_dark.png", compose(image, alpha, dark))
    # 2c folds the P into the A of 2b: the A gets its own left leg down to
    # the baseline, and like the J and X in JAX the P is read on the tops
    # (leg, crossbar, apex) and the A on the walls; the A's counter is the
    # P's hole. 2c_1 also paints the column's fronts above the crossbar
    # teal to close the bowl, 2c_2 adds the leg's foot front, 2c_3 only
    # paints tops.
    leg = [(2, y, 0) for y in range(-2, 4)]
    A_folded = leg + build_A_on_P([])
    crossbar = [(3, 0, 0), (4, 0, 0), (5, 0, 0)]
    P_tops = [(cell, TOP, P_material) for cell in leg + crossbar]
    P_tops.append(((6, 0, 3), TOP, P_material))
    bowl_side = [((6, 0, z), FRONT, P_material) for z in (1, 2, 3)]
    foot = [((2, -2, 0), FRONT, P_material)]
    folded = {
        "2c_1": P_tops + bowl_side,
        "2c_2": P_tops + bowl_side + foot,
        "2c_3": P_tops,
    }
    for name, painted in folded.items():
        design = ([], build_Z(5, 4, 4), A_folded, [], painted)
        blocks = build_logo(design, seam, P_material, A_material)
        image, _ = render_logo(blocks, args.size, *large)
        paz.image.write(f"{directory}/logo_{name}.png", image)
    # 2d makes the P of 2c_2 read first: a solid teal leg, the Z one cube
    # right, and 2d_1 a top-left overhang and longer descender, 2d_2 a
    # raised crossbar so the bowl sits in the upper half like a P's.
    overhang = [(1, 3, 0)]
    designs = {
        "2d_1": build_folded(0, -3, 6, overhang, P_material),
        "2d_2": build_folded(1, -3, 6, [], P_material),
        "2d_3": build_folded(0, -2, 6, [], P_material),
    }
    for name, design in designs.items():
        blocks = build_logo(design, seam, P_material, A_material)
        image, _ = render_logo(blocks, args.size, *large)
        paz.image.write(f"{directory}/logo_{name}.png", image)
