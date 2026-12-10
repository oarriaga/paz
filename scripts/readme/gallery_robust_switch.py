import argparse
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import TEAL, CORAL, INK, GALLERY_SIZE, to_float
from tile_inference import build_canvas

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from robust_outlier_switch import Line, build_switch_model, evaluate


def draw_switches(key, H, W, stdvs, num_observations):
    x = jp.linspace(-1.0, 1.0, num_observations)
    switch_model = build_switch_model(x, stdvs)
    model = paz.marginalize(switch_model, ["z"])
    tuner = paz.AdaptiveStepTuner(0.25)
    model.configure(num_chains=2, warmup=0.25, sigma=0.25, tuner=tuner)
    figure, axis = build_canvas(H, W)
    paz.utils.plot.set_limits(axis, x=(-2.3, 2.3), y=(-2.4, 2.4))
    keys = jax.random.split(key, (2, 2))
    for true_z, (noise_key, infer_key) in enumerate(keys):
        noise = stdvs[true_z] * jax.random.normal(noise_key, x.shape)
        y = evaluate(Line(1.2, -0.2), x) + noise
        args = (switch_model, model, infer_key, x, y)
        line, is_outlier = infer_line(*args)
        offset = 1.15 * (2 * true_z - 1)
        draw_fit(axis, x, y, line, stdvs[int(is_outlier)], offset)
    return figure


def infer_line(switch_model, model, key, x, y):
    posterior = model.infer(key, y, num_samples=600)
    samples = jax.tree.map(jp.ravel, posterior.inverse_samples)
    recover = partial(paz.recover_discrete_posterior, switch_model)
    recover = partial(recover, "z", data=y)
    posterior_z = jax.vmap(recover)(samples).posterior.mean(axis=0)
    line = Line(samples.slope.mean(), samples.bias.mean())
    return line, posterior_z[1] >= posterior_z[0]


def draw_fit(axis, x, y, line, stdv, offset):
    color = to_float(CORAL if stdv > 0.5 else TEAL)
    grid = np.linspace(-1.05, 1.05, 2)
    mean = np.asarray(evaluate(line, grid))
    shifted = grid + offset
    band = (mean - 2.0 * stdv, mean + 2.0 * stdv)
    axis.fill_between(shifted, *band, color=color, alpha=0.3, linewidth=0)
    axis.plot(shifted, mean, color=color, linewidth=5)
    kwargs = {"s": 60, "color": to_float(INK), "zorder": 3, "linewidths": 0}
    axis.scatter(np.asarray(x) + offset, np.asarray(y), **kwargs)


if __name__ == "__main__":
    description = "Draw the README robust regression gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stdvs", nargs=2, type=float, default=[0.2, 1.0])
    parser.add_argument("--num_observations", type=int, default=30)
    parser.add_argument("--output", default="gallery_robust_switch.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    model_args = (tuple(args.stdvs), args.num_observations)
    figure = draw_switches(key, args.height, args.width, *model_args)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
