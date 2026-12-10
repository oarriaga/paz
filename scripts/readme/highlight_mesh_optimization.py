import argparse
from pathlib import Path

import jax.numpy as jp
import numpy as np
import paz

from animation import write_gif
from style import BORDER, downsample, tile_panels

# Animates the output of examples/multi_view_mesh_optimization, run first:
# python3 optimize_mesh.py --mesh_dir <cow_mesh> --output_dir <results>


def animate_fit(results, W, num_frames, num_hold):
    panel_shape = ((W - BORDER) // 2, (W - BORDER) // 2)
    target = load_target(results)
    target = downsample(paz.image.normalize(target), panel_shape)
    paths = sorted((Path(results) / "step_images").glob("step_*.png"))
    frames = []
    for path in select_paths(paths, num_frames):
        image = paz.image.normalize(paz.image.load(path))
        panels = jp.stack([target, downsample(image, panel_shape)])
        frames.append(tile_panels(panels, (1, 2)))
    return frames + [frames[-1]] * num_hold


def load_target(results):
    comparison = paz.image.load(Path(results) / "comparison_view.png")
    width = comparison.shape[1] // 3
    return comparison[:, :width]


def select_paths(paths, num_frames):
    args = np.geomspace(1, len(paths), num_frames) - 1
    return [paths[arg] for arg in np.unique(args.astype(int))]


if __name__ == "__main__":
    description = "Animate the README multi-view mesh optimization highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results", required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--num_hold", type=int, default=12)
    parser.add_argument("--output", default="mesh_optimization.gif")
    args = parser.parse_args()
    shape_args = args.results, args.width, args.num_frames, args.num_hold
    frames = animate_fit(*shape_args)
    write_gif([paz.to_numpy(frame) for frame in frames], args.output)
