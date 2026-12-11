import argparse
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import paz

from style import BORDER, GALLERY_SIZE, downsample, tile_panels

sys.path.append(str(Path(__file__).parents[2] / "examples" / "pix2pose"))
import pipeline
import scenes
from gallery_pix2pose_pipeline import build_renderers


def draw_randomizations(key, H, W, grid, image_size, backgrounds):
    num_rows, num_columns = grid
    render_image, render_coordinates = build_renderers(image_size)
    backgrounds = pipeline.load_backgrounds(backgrounds, image_size, 400)
    randomize = jax.jit(paz.image.randomize_rendered_image)
    size = (H - (num_rows - 1) * BORDER) // num_rows
    panels = []
    for row_key in jax.random.split(key, num_rows):
        pose_key, randomize_key = jax.random.split(row_key)
        pose = scenes.sample_pose(pose_key, (0.35, 0.45))
        image = render_image(pose)
        _, mask = render_coordinates(pose)
        panels.append(downsample(paz.image.normalize(image), (size, size)))
        column_keys = jax.random.split(randomize_key, num_columns - 1)
        for column_key in column_keys:
            randomized = randomize(column_key, image, mask, backgrounds)
            randomized = paz.image.normalize(randomized)
            panels.append(downsample(randomized, (size, size)))
    mosaic = tile_panels(jp.stack(panels), grid)
    return downsample(paz.image.normalize(mosaic), (H, W))


if __name__ == "__main__":
    description = "Draw the README Pix2Pose domain randomization image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--grid", nargs=2, type=int, default=[3, 4])
    parser.add_argument("--image_size", type=int, default=160)
    backgrounds = "~/.keras/paz/datasets/voc-backgrounds"
    backgrounds = os.path.expanduser(backgrounds)
    parser.add_argument("--backgrounds", default=backgrounds)
    output = "gallery_pix2pose_randomization.png"
    parser.add_argument("--output", default=output)
    args = parser.parse_args()
    key = jax.random.PRNGKey(args.seed)
    draw_args = (tuple(args.grid), args.image_size, args.backgrounds)
    image = draw_randomizations(key, args.height, args.width, *draw_args)
    paz.image.write(args.output, image)
