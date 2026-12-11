import argparse
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import paz

from style import GROUND, INK, BORDER, GALLERY_SIZE, downsample, tile_panels

sys.path.append(str(Path(__file__).parents[2] / "examples" / "pix2pose"))
import pipeline
import scenes


def draw_pipeline(key, H, W, num_poses, image_size, backgrounds):
    render_image, render_coordinates = build_renderers(image_size)
    pose_key, randomize_key = jax.random.split(key)
    pose_keys = jax.random.split(pose_key, num_poses)
    poses = [scenes.sample_pose(key, (0.35, 0.45)) for key in pose_keys]
    views = pipeline.render_views(render_image, render_coordinates, poses)
    images, coordinates, masks = views
    backgrounds = pipeline.load_backgrounds(backgrounds, image_size, 200)
    randomize = paz.image.randomize_rendered_image
    randomize = jax.jit(jax.vmap(randomize, in_axes=(0, 0, 0, None)))
    randomize_keys = jax.random.split(randomize_key, num_poses)
    inputs = randomize(randomize_keys, images, masks, backgrounds) / 255.0
    masks = masks[..., None]
    coordinates = masks * coordinates + (1.0 - masks) * INK
    masks = masks * GROUND + (1.0 - masks) * INK
    panel_shape = ((H - BORDER) // 2, (W - 2 * BORDER) // 3)
    panels = []
    for row in zip(inputs, coordinates, masks):
        panels.extend([crop_panel(image, panel_shape) for image in row])
    mosaic = tile_panels(jp.stack(panels), (num_poses, 3))
    return downsample(paz.image.normalize(mosaic), (H, W))


def build_renderers(image_size):
    size = (image_size, image_size)
    intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 4, *size)
    mesh = scenes.build_mesh(scenes.download_power_drill(), 20000)
    args = (mesh, size, 0.4, intrinsics, 4096, (2, 2))
    render_image = scenes.build_image_renderer(*args)
    coordinate_args = (mesh, size, intrinsics)
    render_coordinates = scenes.build_coordinate_renderer(*coordinate_args)
    return render_image, render_coordinates


def crop_panel(image, shape):
    H, W = shape
    image = paz.image.resize(jp.asarray(image, jp.float32), (H, H))
    left = (H - W) // 2
    return paz.image.denormalize(jp.clip(image[:, left:left + W], 0.0, 1.0))


if __name__ == "__main__":
    description = "Draw the README Pix2Pose data pipeline gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_poses", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=256)
    backgrounds = "~/.keras/paz/datasets/voc-backgrounds"
    backgrounds = os.path.expanduser(backgrounds)
    parser.add_argument("--backgrounds", default=backgrounds)
    parser.add_argument("--output", default="gallery_pix2pose_pipeline.png")
    args = parser.parse_args()
    key = jax.random.PRNGKey(args.seed)
    draw_args = (args.num_poses, args.image_size, args.backgrounds)
    image = draw_pipeline(key, args.height, args.width, *draw_args)
    paz.image.write(args.output, image)
