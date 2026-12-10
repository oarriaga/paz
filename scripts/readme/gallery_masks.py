import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import DANDELION, TEAL, CORAL, INK, GALLERY_SIZE, BORDER
from style import downsample, tile_panels
from hero import build_ground, build_matte
from gallery_phong_realism import label

# The example `mask_boxes.py` renders its cube grid at import time, so the
# grid is rebuilt here with fewer, larger cubes in the README palette.
SIDE = 5
FRACTIONS = [1.0, 0.6, 0.3, 0.1]


def draw_masks(key, H, W):
    shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    color_key, *mask_keys = jax.random.split(key, 1 + len(FRACTIONS))
    scene = build_scene(color_key)
    render = jax.jit(paz.lock(render_masked, shape, scene))
    panels = []
    for mask_key, fraction in zip(mask_keys, FRACTIONS):
        mask = sample_mask(mask_key, fraction)
        message = f"{int(jp.sum(mask)) - 1} cubes"
        panels.append(label(downsample(render(mask), shape), message))
    return tile_panels(np.stack(panels), (2, 2))


def sample_mask(key, fraction):
    is_kept = jax.random.uniform(key, (SIDE**3,)) < fraction
    return jp.concatenate([jp.array([True]), is_kept])


def render_masked(mask, shape, scene):
    render_shape = (2 * shape[0], 2 * shape[1])
    intrinsics = paz.graphics.camera.compute_intrinsics(0.56, *render_shape)
    camera = paz.SE3.view_transform(*build_camera())
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-6.0, 10.0, 8.0]))
    args = render_shape, intrinsics, camera, scene, mask, light, (1, 1)
    image, _ = paz.graphics.render(*args, 2**12, True)
    return image


def build_camera():
    eye = jp.array([5.0, 5.5, 7.0])
    target = jp.array([0.0, 1.5, 0.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_scene(key):
    palette = jp.stack([TEAL, CORAL, DANDELION, INK])
    choices = jax.random.randint(key, (SIDE**3,), 0, len(palette))
    cubes = []
    for center, choice in zip(build_centers(), choices):
        pose = paz.SE3.translation(center) @ paz.SE3.scaling(jp.full(3, 0.2))
        cubes.append(paz.graphics.Cube(pose, build_matte(palette[choice])))
    return paz.graphics.Scene([build_ground()] + cubes)


def build_centers():
    steps = 0.5 * jp.arange(SIDE) - 0.25 * (SIDE - 1)
    x, y, z = jp.meshgrid(steps, steps, steps, indexing="ij")
    centers = jp.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    return centers + jp.array([0.0, 0.25 * SIDE - 0.05, 0.0])


if __name__ == "__main__":
    description = "Render the README shape mask gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--output", default="gallery_masks.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    paz.image.write(args.output, draw_masks(key, args.height, args.width))
