import argparse
from pathlib import Path

import jax.numpy as jp
import paz

from animation import write_gif
from style import BORDER, downsample, tile_panels

# Animates the output of examples/bayesian_inverse_graphics, run in order:
# optimize_scene, optimize_bijectors, extract_features, learn_concept.
# `--shot` is the CONCEPT-*/SHOT-* directory written by learn_concept.


def animate_posterior(shot, W, num_hold):
    panel_W = (W - BORDER) // 2
    panel_shape = (3 * panel_W // 4, panel_W)
    observed = load_panel(Path(shot) / "true_image.png", panel_shape)
    paths = sorted((Path(shot) / "posterior_samples").glob("*.png"))
    frames = []
    for path in paths:
        panels = jp.stack([observed, load_panel(path, panel_shape)])
        frames.append(tile_panels(panels, (1, 2)))
    mean = load_panel(Path(shot) / "mean_image.png", panel_shape)
    frames += [tile_panels(jp.stack([observed, mean]), (1, 2))] * num_hold
    return frames


def load_panel(path, shape):
    return downsample(paz.image.normalize(paz.image.load(path)), shape)


if __name__ == "__main__":
    description = "Animate the README Bayesian inverse graphics highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--shot", required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_hold", type=int, default=4)
    parser.add_argument("--output", default="bayesian_inverse_graphics.gif")
    args = parser.parse_args()
    frames = animate_posterior(args.shot, args.width, args.num_hold)
    write_gif([paz.to_numpy(frame) for frame in frames], args.output, 4)
