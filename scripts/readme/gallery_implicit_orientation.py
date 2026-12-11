import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import paz

from style import GROUND, BORDER, GALLERY_SIZE, downsample, tile_panels

examples = Path(__file__).parents[2] / "examples"
sys.path.append(str(examples / "implicit_orientation_learning"))
import scenes
from eval import augment_views

COLUMNS = (1, 3, 6, 8)


def draw_views(key, H, W, image_size, distance):
    num_columns = len(COLUMNS)
    mesh = scenes.build_mesh()
    render = scenes.build_renderer(mesh, image_size, distance)
    codebook = scenes.render_views(render, select_poses(distance))
    pose_key, augment_key = jax.random.split(key)
    training_poses = scenes.random_poses(pose_key, num_columns, distance)
    training = scenes.render_views(render, training_poses)
    training = augment_views(training, augment_key)
    codebook = paz.image.normalize(codebook)
    is_object = jp.any(codebook < 0.9, axis=-1, keepdims=True)
    codebook = jp.where(is_object, codebook, GROUND)
    panels = jp.concatenate([codebook, paz.image.normalize(training)])
    size = (H - 2 * BORDER) // 3
    panels = jax.vmap(downsample, in_axes=(0, None))(panels, (size, size))
    mosaic = tile_panels(panels, (3, num_columns))
    return downsample(paz.image.normalize(mosaic), (H, W))


def select_poses(distance):
    # Eight views of the 10 x 10 codebook built by `demo.py`.
    poses = scenes.grid_poses(10, 10, distance)
    return [poses[10 * row + column] for row in (2, 6) for column in COLUMNS]


if __name__ == "__main__":
    description = "Draw the README implicit orientation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--image_size", type=int, default=160)
    parser.add_argument("--distance", type=float, default=2.5)
    parser.add_argument("--output", default="gallery_implicit_orientation.png")
    args = parser.parse_args()
    key = jax.random.PRNGKey(args.seed)
    draw_args = (args.image_size, args.distance)
    image = draw_views(key, args.height, args.width, *draw_args)
    paz.image.write(args.output, image)
