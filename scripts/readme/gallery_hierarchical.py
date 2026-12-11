import argparse
import sys
from pathlib import Path

import jax
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, INK, GALLERY_SIZE, to_float
from tile_inference import build_canvas

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from hierarchical_linear_regression import Hyperparameters, sample_data
from hierarchical_linear_regression import build_noncentered_model
from hierarchical_linear_regression import compute_group_lines


def draw_groups(key, H, W, num_groups, num_per_group):
    keys = jax.random.split(key, 3)
    stdvs = {"sigma_slope": 0.6, "sigma_intercept": 0.5, "sigma_obs": 0.08}
    truth = Hyperparameters(0.4, 0.3, **stdvs)
    X, y, groups, _, _ = sample_data(keys[0], num_groups, num_per_group, truth)
    model = build_noncentered_model(X, groups, num_groups)
    tuner = paz.AdaptiveDiagonalTuner(0.02, 500, 20)
    model.configure(num_chains=4, warmup=0.2, sigma=0.02, tuner=tuner)
    samples = model.infer(keys[1], y, num_samples=20_000).samples
    slopes, intercepts = compute_group_lines(samples)
    figure, axis = build_canvas(H, W)
    margin = 0.15 * (y.max() - y.min())
    limits = (float(y.min() - margin), float(y.max() + margin))
    paz.utils.plot.set_limits(axis, x=(-0.05, 1.05), y=limits)
    colors = [TEAL, CORAL, DANDELION]
    for group, color in enumerate(colors[:num_groups]):
        lines = (slopes[::2000, :, group], intercepts[::2000, :, group])
        draw_lines(axis, *lines, color, 0.3, 3.0, "-")
        is_group = groups == group
        kwargs = {"s": 90, "color": to_float(color), "zorder": 3}
        kwargs.update({"edgecolors": to_float(GROUND), "linewidths": 1.5})
        axis.scatter(X[is_group], y[is_group], **kwargs)
    pooled = (samples.mu_slope.mean(), samples.mu_intercept.mean())
    draw_lines(axis, *pooled, INK, 1.0, 5.0, "--")
    return figure


def draw_lines(axis, slopes, intercepts, color, alpha, width, style):
    x = np.array([-0.1, 1.1])
    slopes, intercepts = np.ravel(slopes), np.ravel(intercepts)
    kwargs = {"color": to_float(color), "alpha": alpha, "linewidth": width}
    for slope, intercept in zip(slopes, intercepts):
        axis.plot(x, slope * x + intercept, style, **kwargs)


if __name__ == "__main__":
    description = "Draw the README hierarchical regression gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_groups", type=int, default=3)
    parser.add_argument("--num_per_group", type=int, default=12)
    parser.add_argument("--output", default="gallery_hierarchical.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    sizes = (args.num_groups, args.num_per_group)
    figure = draw_groups(key, args.height, args.width, *sizes)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
