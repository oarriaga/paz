import argparse
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import DANDELION, TEAL, INK, GALLERY_SIZE, to_float
from tile_inference import build_canvas

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from change_point_switch import Line, build_switch_model, compute_piecewise


def draw_change_point(key, H, W, stdv, switch_index):
    keys = jax.random.split(key, 2)
    lines = (Line(1.0, 0.2), Line(-0.6, 0.8))
    x = jp.linspace(-1.0, 1.0, 40)
    is_left = jp.arange(len(x)) <= switch_index
    noise = stdv * jax.random.normal(keys[0], x.shape)
    y = compute_piecewise(x, *lines, is_left) + noise
    draws, switch = infer_switch(keys[1], x, y, stdv)
    positions = 0.5 * (x[:-1] + x[1:])
    figure, axis = build_canvas(H, W)
    paz.utils.plot.set_limits(axis, x=(-1.08, 1.08), y=(-1.2, 1.4))
    width = 0.9 * float(positions[1] - positions[0])
    bars = paz.to_numpy(0.9 * switch / switch.max())
    kwargs = {"color": to_float(DANDELION), "width": width, "bottom": -1.2}
    axis.bar(paz.to_numpy(positions), bars, **kwargs)
    draw_mean(axis, draws, positions[jp.argmax(switch)])
    kwargs = {"s": 70, "color": to_float(INK), "linewidths": 0, "zorder": 3}
    axis.scatter(paz.to_numpy(x), paz.to_numpy(y), **kwargs)
    return figure


def infer_switch(key, x, y, stdv):
    switch_model = build_switch_model(x, stdv)
    model = paz.marginalize(switch_model, ["switch_index"])
    tuner = paz.AdaptiveStepTuner(0.25)
    model.configure(num_chains=4, warmup=0.2, sigma=0.25, tuner=tuner)
    posterior = model.infer(key, y, num_samples=5_000)
    draws = jax.tree.map(jp.ravel, posterior.inverse_samples)
    recover = partial(paz.recover_discrete_posterior, switch_model)
    recover = partial(recover, "switch_index", data=y)
    return draws, jax.vmap(recover)(draws).posterior.mean(axis=0)


def draw_mean(axis, draws, switch_x):
    means = jax.tree.map(jp.mean, draws)
    left = Line(means.slope_left, means.bias_left)
    right = Line(means.slope_right, means.bias_right)
    grid = jp.linspace(-1.1, 1.1, 400)
    mean = compute_piecewise(grid, left, right, grid <= switch_x)
    kwargs = {"color": to_float(TEAL), "linewidth": 6}
    axis.plot(paz.to_numpy(grid), paz.to_numpy(mean), **kwargs)


if __name__ == "__main__":
    description = "Draw the README change point gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--stdv", type=float, default=0.25)
    parser.add_argument("--switch_index", type=int, default=17)
    parser.add_argument("--output", default="gallery_change_point.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    model_args = (args.stdv, args.switch_index)
    figure = draw_change_point(key, args.height, args.width, *model_args)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
