import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
import paz.utils.plot as plot

from style import GROUND, TEAL, CORAL, INK, TILE_SIZE, to_float


def draw_regression(key, H, W):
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
    slopes, biases = posterior.slope[::200, 0], posterior.bias[::200, 0]
    draw_lines(axis, x, slopes, biases, TEAL, 0.4)
    plot.scatter(x, y, axis, alpha=1.0, s=12, color=to_float(INK))
    return figure


def build_model(x, low, high):
    standard = paz.distributions.Normal(0.0, 1.0)
    slope = paz.Prior(standard, name="slope")
    bias = paz.Prior(standard, name="bias")
    affine = [paz.bijectors.Shift(low), paz.bijectors.Scale(high - low)]
    bijector = paz.bijectors.Chain(affine + [paz.bijectors.Sigmoid()])
    stdv = paz.Prior(paz.distributions.Uniform(low, high), bijector, "stdv")
    y = paz.Observable(Likelihood(x), name="y")(slope, bias, stdv)
    return paz.PGM([slope, bias, stdv], [y], "line")


def Likelihood(x):
    def apply(slope, bias, stdv):
        return paz.distributions.Normal(slope * x + bias, stdv)

    return apply


def build_canvas(H, W):
    dpi = 100
    figure, axis = plot.subplots(figsize=(W / dpi, H / dpi), dpi=dpi)
    figure.set_facecolor(to_float(GROUND))
    axis.set_position([0.0, 0.0, 1.0, 1.0])
    axis.set_axis_off()
    plot.set_limits(axis, x=(-1.15, 1.15), y=(-1.15, 1.45))
    return figure, axis


def draw_lines(axis, x, slopes, biases, color, alpha):
    x = 1.2 * x
    lines = slopes[:, None] * x[None, :] + biases[:, None]
    kwargs = {"color": to_float(color), "alpha": alpha, "linewidth": 1.0}
    for line in paz.to_numpy(lines):
        axis.plot(x, line, solid_capstyle="round", **kwargs)


if __name__ == "__main__":
    description = "Draw the README probabilistic programming tile"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=TILE_SIZE[1])
    parser.add_argument("--height", type=int, default=TILE_SIZE[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="tile_inference.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    figure = draw_regression(key, args.height, args.width)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
