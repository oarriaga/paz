import argparse
from pathlib import Path

import jax.numpy as jp
import numpy as np
import paz
from paz.datasets import clevrpose

from animation import write_gif
from style import BORDER, downsample, tile_panels

# Animates the outputs of examples/zero_shot_scene_reconstruction, run first:
# reconstruct_with_shapes.py, then reconstruct_with_meshes.py.
STAGES = ["scene_trace", "material_trace", "shape_trace"]


def animate_reconstruction(shapes, meshes, concept_arg, W, num_hold):
    panel_W = (W - BORDER) // 2
    panel_shape = (3 * panel_W // 4, panel_W)
    observed = paz.image.normalize(clevrpose.load(concept_arg)[0].image)
    observed = downsample(observed, panel_shape)
    paths = []
    for stage in STAGES:
        paths += select_paths(Path(shapes) / stage, 5)
    paths += select_paths(Path(meshes) / "mesh_trace", 8)
    orbit = select_paths(Path(meshes) / "round_images", 12)
    frames = [draw_frame(observed, path, panel_shape) for path in paths]
    frames += [frames[-1]] * num_hold
    for path in orbit:
        frames.append(draw_frame(observed, path, panel_shape))
    return frames


def select_paths(directory, num_frames):
    paths = sorted(Path(directory).glob("*.png"))
    args = np.linspace(0, len(paths) - 1, num_frames).astype(int)
    return [paths[arg] for arg in np.unique(args)]


def draw_frame(observed, path, panel_shape):
    image = paz.image.normalize(paz.image.load(path))
    panels = jp.stack([observed, downsample(image, panel_shape)])
    return tile_panels(panels, (1, 2))


if __name__ == "__main__":
    description = "Animate the README zero-shot reconstruction highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--shapes_root", required=True)
    parser.add_argument("--meshes_root", required=True)
    parser.add_argument("--concept_arg", type=int, default=0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_hold", type=int, default=5)
    parser.add_argument("--output", default="zero_shot_reconstruction.gif")
    args = parser.parse_args()
    roots = args.shapes_root, args.meshes_root, args.concept_arg
    frames = animate_reconstruction(*roots, args.width, args.num_hold)
    write_gif([paz.to_numpy(frame) for frame in frames], args.output)
