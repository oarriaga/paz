import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
import paz.utils.plot as plot

from style import TEAL, CORAL, INK, to_float
from animation import write_gif
from tile_inference import build_model, build_canvas, draw_lines


def animate_posterior(key, H, W, num_frames, num_samples):
    keys = jax.random.split(key, 3)
    x = jp.linspace(-1.0, 1.0, 24)
    y = 0.6 * x + 0.2 + 0.25 * jax.random.normal(keys[0], x.shape)
    model = build_model(x, 0.01, 0.5)
    prior = model.sample(keys[1], num_samples=30)
    # No warmup and no tuning, so the chains start at prior draws.
    model.configure(num_chains=6, warmup=0, sigma=0.04)
    chains = model.infer(keys[2], y, num_samples=num_samples).samples
    figure, axis = build_canvas(H, W)
    draw_lines(axis, x, prior.slope, prior.bias, CORAL, 0.3)
    plot.scatter(x, y, axis, alpha=1.0, s=10, color=to_float(INK))
    current = draw_current(axis, x, chains.slope[0], chains.bias[0])
    steps = np.geomspace(1, num_samples, num_frames).astype(int) - 1
    steps = np.unique(steps)
    frames = []
    for step in steps:
        slopes, biases = chains.slope[step], chains.bias[step]
        draw_lines(axis, x, slopes, biases, TEAL, 0.12)
        move_lines(current, x, slopes, biases)
        frames.append(capture(figure))
    return frames


def draw_current(axis, x, slopes, biases):
    x = 1.2 * x
    values = slopes[:, None] * x[None, :] + biases[:, None]
    lines = []
    for value in paz.to_numpy(values):
        lines.extend(axis.plot(x, value, color=to_float(TEAL), linewidth=2.0))
    return lines


def move_lines(lines, x, slopes, biases):
    x = 1.2 * x
    values = slopes[:, None] * x[None, :] + biases[:, None]
    for line, value in zip(lines, paz.to_numpy(values)):
        line.set_ydata(value)


def capture(figure):
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()


if __name__ == "__main__":
    description = "Animate the README probabilistic programming highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--num_frames", type=int, default=40)
    parser.add_argument("--num_samples", type=int, default=1_500)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="posterior.gif")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    sizes = args.height, args.width, args.num_frames, args.num_samples
    frames = animate_posterior(key, *sizes)
    frames = frames + [frames[-1]] * args.fps
    write_gif(frames, args.output, args.fps)
