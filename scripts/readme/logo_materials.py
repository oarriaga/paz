import argparse
import time
from collections import namedtuple

import jax
import jax.numpy as jp
import paz

from style import TEAL, CORAL, DANDELION, downsample
from logo import P, to_cells, build_Z, build_A_on_P, build_bowl_walls
from logo import build_logo, compute_center, build_camera

# The refined logos 2b and 2a of `logo.py` with the tracer's materials:
# refracting glass, Cook-Torrance gold and a mirror floor, under a soft
# area light.
# The tracer follows one ray per bounce, so glass refracts but drops its
# Fresnel reflection, casts no shadow and tints only by its own shading.
COLORS = {"P": TEAL, "A": DANDELION, "Z": CORAL}
HALF_SIZE = 0.494
# How far the view drops below the letters and how tall it is.
Frame = namedtuple("Frame", ["drop", "size"])
SHADOW_FRAME = Frame(0.4, 9.0)


def render_variant(nodes, lights, num_bounces, frame, H, W):
    shape = (2 * H, 2 * W)
    distance = 800.0
    y_FOV = 2.0 * jp.arctan(frame.size / (2.0 * distance))
    intrinsics = paz.graphics.camera.compute_intrinsics(y_FOV, *shape)
    camera = build_camera(distance, jp.zeros(3))
    drop = frame.drop * jp.array([0.0, 1.0, 1.0]) / jp.sqrt(2.0)
    center = compute_center(nodes[:-1], camera) - drop
    camera = build_camera(distance, center)
    args = shape, intrinsics, camera, paz.graphics.Scene(nodes), None
    args += lights, (1, 1), 2**12, True, None, num_bounces
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def build_glass_A(blocks):
    painted = paint(blocks, {"P": build_matte, "Z": build_matte}, build_glass)
    return place_on_white(painted, painted)


def build_checker_glass(blocks):
    # Every other cube in glass, as on a checkerboard.
    cells = [cell_of(block) for block in blocks]
    glass_cells = [cell for cell in cells if sum(cell) % 2 == 0]
    painted = paint_cells(blocks, glass_cells)
    return place_on_white(painted, painted)


def build_jewels(blocks):
    # Every cube a glass shell around a smaller matte core.
    shrink = paz.SE3.scaling(jp.full(3, 0.6))
    nodes = []
    for block in blocks:
        color = COLORS[name_letter(block)]
        core = block._replace(transform=block.transform @ shrink)
        nodes.append(block._replace(material=build_glass(color)))
        nodes.append(core._replace(material=build_matte(color)))
    return place_on_white(nodes, blocks)


def build_gold_A(blocks):
    # Cook-Torrance needs every shape in it and lights scaled by pi.
    builders = {"P": build_rough, "Z": build_rough}
    painted = paint(blocks, builders, lambda color: build_gold())
    floor = paz.graphics.CookTorranceMaterial(jp.ones(3), 0.14, 0.04, 0.9)
    lights = build_lights(jp.pi)
    return add_floor(painted, 0.5, floor), lights, 2, SHADOW_FRAME


def build_mirror_floor(blocks):
    # A floor near edge on mirrors the letters from almost the same view,
    # so the reflection still reads as PAZ.
    painted = paint(blocks, {"P": build_matte, "Z": build_matte}, build_matte)
    floor = paz.graphics.Material(jp.ones(3), 0.68, 0.8, 0.0, 10.0, 0.6)
    nodes = add_floor(painted, 0.08, floor)
    return nodes, build_lights(1.0), 3, Frame(3.3, 13.5)


def place_on_white(nodes, blocks):
    # Six bounces carry a ray through two glass cubes to the floor.
    floor = build_floor(blocks, 0.5, build_white(0.0))
    return nodes + [floor], build_lights(1.0), 6, SHADOW_FRAME


def build_lights(intensity):
    # A soft key from the right and above shades the right faces most and
    # the fronts least. The point light at the mirror of the eye about the
    # top faces whitens them with its highlight.
    direction = paz.algebra.normalize(jp.array([0.7, -0.35, 0.62]))
    side = paz.algebra.normalize(jp.cross(direction, jp.array([0, 0, 1.0])))
    rise = jp.cross(direction, side)
    size = 20.0
    corner = 200.0 * direction - 0.5 * size * (side + rise)
    args = jp.full(3, intensity), corner, size * side, size * rise, 6, 6
    key = paz.graphics.AreaLight(*args, jax.random.key(0))
    top = 1000.0 * paz.algebra.normalize(jp.array([-1.0, 1.0, 1.0]))
    top = paz.graphics.PointLight(jp.full(3, 0.25 * intensity), top)
    return [key, top]


def add_floor(blocks, tilt, material):
    return blocks + [build_floor(blocks, tilt, material)]


def build_floor(blocks, tilt, material):
    # The lowest cubes of all letters have y + z = -2, so a floor normal to
    # the screen's up (0, 1, 1) carries them all, but the eye sees it edge
    # on; tilting it toward the eye shows it under the letters.
    up = paz.algebra.normalize(jp.array([0.0, 1.0, 1.0]))
    view = paz.algebra.normalize(jp.array([1.0, -1.0, 1.0]))
    normal = jp.cos(tilt) * up + jp.sin(tilt) * view
    side = paz.algebra.normalize(jp.cross(normal, jp.array([0.0, 0.0, 1.0])))
    rotation = jp.stack([side, normal, jp.cross(side, normal)], axis=1)
    height = compute_lowest_height(blocks, normal)
    pose = jp.eye(4).at[:3, :3].set(rotation).at[:3, 3].set(height * normal)
    return paz.graphics.Plane(pose, material)


def compute_lowest_height(blocks, normal):
    centers = jp.stack([block.transform[:3, 3] for block in blocks])
    reach = HALF_SIZE * jp.sum(jp.abs(normal))
    return jp.min(centers @ normal) - reach


def paint_cells(blocks, glass_cells):
    painted = []
    for block in blocks:
        color = COLORS[name_letter(block)]
        if cell_of(block) in glass_cells:
            material = build_glass(color)
        else:
            material = build_matte(color)
        painted.append(block._replace(material=material))
    return painted


def paint(blocks, builders, build_A):
    # The A's walls are plates off the cell grid; they follow the A.
    builders = {**builders, "A": build_A}
    painted = []
    for block in blocks:
        letter = name_letter(block)
        material = builders[letter](COLORS[letter])
        painted.append(block._replace(material=material))
    return painted


def name_letter(block):
    color = block.material.color
    if jp.allclose(color, TEAL):
        name = "P"
    elif jp.allclose(color, CORAL):
        name = "Z"
    else:
        name = "A"
    return name


def cell_of(block):
    return tuple(int(x) for x in jp.round(block.transform[:3, 3]))


def build_matte(color):
    return paz.graphics.Material(color, 0.2, 1.0, 1.2, 300.0)


def build_glass(color):
    return paz.graphics.Material(color, 0.2, 1.0, 1.2, 300.0, 0.0, 0.7, 1.5)


def build_white(reflective):
    return paz.graphics.Material(jp.ones(3), 0.44, 0.8, 0.0, 10.0, reflective)


def build_rough(color):
    return paz.graphics.CookTorranceMaterial(color, 0.07, 0.04, 0.35)


def build_gold():
    args = jp.array([1.0, 0.71, 0.29]), 0.13, 0.04, 0.7, 1.0
    return paz.graphics.CookTorranceMaterial(*args)


if __name__ == "__main__":
    description = "Render the PAZ logo with glass, gold and a mirror"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--directory", default=".")
    parser.add_argument("--designs", default="2b,2a")
    names = "glass_A,mirror_floor,jewels,gold_A,checker_glass"
    parser.add_argument("--variants", default=names)
    args = parser.parse_args()
    shape = (args.height, args.width)
    P_cells = to_cells(P, (0, 0, 0))
    walls = build_bowl_walls(P_cells)
    feet = {"2a": [(2, -1, 0), (2, -2, 0)], "2b": [(3, -1, 0)]}
    variants = {
        "glass_A": build_glass_A,
        "checker_glass": build_checker_glass,
        "jewels": build_jewels,
        "gold_A": build_gold_A,
        "mirror_floor": build_mirror_floor,
    }
    for design in args.designs.split(","):
        A_cells = build_A_on_P(feet[design])
        design_cells = P_cells, build_Z(5, 4, 4), A_cells, walls
        blocks = build_logo(design_cells, HALF_SIZE, build_matte(DANDELION))
        for name in args.variants.split(","):
            start = time.time()
            render_args = *variants[name](blocks), *shape
            image = render_variant(*render_args)
            print(design, name, f"{time.time() - start:.1f} s")
            path = f"{args.directory}/logo_fx_{design}_{name}.png"
            paz.image.write(path, image)
