import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
import paz.utils.plot as plot

from style import TEAL, CORAL, INK, to_float
from animation import write_gif
from tile_inference import build_model, build_canvas, draw_lines


def animate_posterior(key, H, W, num_frames, lines_per_frame):
    keys = jax.random.split(key, 3)
    x = jp.linspace(-1.0, 1.0, 24)
    y = 0.6 * x + 0.2 + 0.25 * jax.random.normal(keys[0], x.shape)
    model = build_model(x, 0.01, 0.5)
    prior = model.sample(keys[1], num_samples=30)
    tuner = paz.AdaptiveStepTuner(0.01)
    model.configure(num_chains=4, warmup=0.2, tuner=tuner)
    posterior = model.infer(keys[2], y, num_samples=5_000).samples
    figure, axis = build_canvas(H, W)
    draw_lines(axis, x, prior.slope, prior.bias, CORAL, 0.3)
    plot.scatter(x, y, axis, alpha=1.0, s=10, color=to_float(INK))
    stride = 5_000 // (num_frames * lines_per_frame)
    slopes, biases = posterior.slope[::stride, 0], posterior.bias[::stride, 0]
    frames = []
    for frame_arg in range(num_frames):
        start = frame_arg * lines_per_frame
        stop = start + lines_per_frame
        args = slopes[start:stop], biases[start:stop], TEAL, 0.3
        draw_lines(axis, x, *args)
        frames.append(capture(figure))
    return frames


def capture(figure):
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()


if __name__ == "__main__":
    description = "Animate the README probabilistic programming highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--num_frames", type=int, default=30)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="posterior.gif")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    frames = animate_posterior(key, args.height, args.width, args.num_frames, 2)
    frames = frames + [frames[-1]] * args.fps
    write_gif(frames, args.output, args.fps)
