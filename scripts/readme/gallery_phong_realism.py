import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, INK, GALLERY_SIZE, BORDER
from style import downsample, tile_panels, to_uint8

examples = Path(__file__).parents[2] / "examples"
sys.path.append(str(examples / "differentiable_shape_rendering"))
from phong_realism_levels import build_ambient_scene, build_phong_scene
from phong_realism_levels import build_point_light, build_area_light
from phong_realism_levels import build_scene, build_materials

LABELS = ["ambient", "+ Phong terms", "+ shadows",
          "+ soft shadows", "+ reflections"]


def draw_levels(H, W):
    panel_shape = ((H - BORDER) // 2, (W - 2 * BORDER) // 3)
    panels = [label(*pair) for pair in zip(render_levels(panel_shape), LABELS)]
    panels.append(draw_title(panel_shape))
    sheet = tile_panels(np.stack(panels), (2, 3))
    return downsample(sheet / 255.0, (H, W))


def render_levels(shape):
    point_light, area_light = build_point_light(), build_area_light()
    phong_scene = build_phong_scene(0.0)
    levels = [(build_ambient_scene(), point_light, False, 1, 2)]
    levels.append((phong_scene, point_light, False, 1, 2))
    levels.append((phong_scene, point_light, True, 1, 2))
    levels.append((phong_scene, area_light, True, 1, 2))
    levels.append((build_reflective_scene(), area_light, True, 4, 4))
    return [render_level(shape, *level) for level in levels]


def build_reflective_scene():
    # The example mirrors 30% on every surface, which mixes the white floor
    # into the spheres and draws the horizon across them as a hard band.
    floor, red, blue = build_materials(0.0)
    floor = floor._replace(reflective=0.2)
    red, blue = red._replace(reflective=0.05), blue._replace(reflective=0.05)
    return build_scene(floor, red, blue)


def render_level(shape, scene, lights, shadows, num_bounces, scale):
    H, W = shape
    render_shape = (scale * H, scale * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.62, *render_shape)
    args = render_shape, intrinsics, build_camera_pose(), scene, None, lights
    args += (1, 1), 2**12, shadows, None, num_bounces
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, shape)


def build_camera_pose():
    # The example frames a 4:3 image; the narrower panels need the camera
    # aimed between the two spheres.
    target = jp.array([-0.15, 0.4, 0.0])
    up = jp.array([0.0, 1.0, 0.0])
    return paz.SE3.view_transform(jp.array([2.3, 1.5, 2.5]), target, up)


def label(image, message):
    band = 0.35 * image[:36] + 0.65 * paz.image.denormalize(INK)
    image = paz.to_numpy(image.at[:36].set(band.astype(image.dtype)))
    return paz.draw.text(image, message, (10, 25), 0.62, (255, 255, 255), 1)


def draw_title(shape):
    canvas = np.full((*shape, 3), to_uint8(GROUND), np.uint8)
    for message, y in [("Phong", 96), ("realism", 136)]:
        args = message, (24, y), 1.3, to_uint8(INK), 2
        canvas = paz.draw.text(canvas, *args)
    return canvas


if __name__ == "__main__":
    description = "Draw the README Phong realism levels gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_phong_realism.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_levels(args.height, args.width))
