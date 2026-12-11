import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
import paz.utils.plot as plot

from style import GROUND, DANDELION, TEAL, CORAL, INK, to_float


def draw_densities(key, H, W):
    distributions = paz.distributions
    pushed = build_pushed()
    panels = [
        ("Normal(0, 1)", distributions.Normal(0.0, 1.0), (-4.0, 4.0)),
        ("TruncatedNormal", build_truncated(), (-4.0, 4.0)),
        ("Beta(2, 5)", distributions.Beta(2.0, 5.0), (0.001, 0.999)),
        ("VonMises(0, 4)", distributions.VonMises(0.0, 4.0), (-jp.pi, jp.pi)),
        ("MixtureSameFamily", build_mixture(), (-4.0, 4.0)),
        ("Normal through Exp", pushed, (0.01, 4.0)),
    ]
    figure, axes = build_figure(H, W)
    colors = [TEAL, CORAL, DANDELION, INK, TEAL, CORAL]
    for axis, panel, color in zip(axes.ravel(), panels, colors):
        draw_density(axis, *panel, color)
    samples = pushed.sample(4_000, key)
    draw_histogram(axes[1, 2], samples, (0.01, 4.0))
    figure.tight_layout(pad=0.6)
    return figure


def build_truncated():
    return paz.distributions.TruncatedNormal(0.5, 1.5, -1.0, 2.5)


def build_mixture():
    weights = paz.distributions.Categorical(probs=jp.array([0.3, 0.5, 0.2]))
    locations, scales = jp.array([-2.0, 0.0, 2.2]), jp.array([0.5, 0.7, 0.4])
    components = paz.distributions.Normal(locations, scales)
    return paz.distributions.MixtureSameFamily(weights, components)


def build_pushed():
    normal = paz.distributions.Normal(0.0, 0.5)
    exponential = paz.bijectors.Exp()
    return paz.distributions.TransformedDistribution(normal, exponential)


def build_figure(H, W):
    dpi = 100
    figure, axes = plot.subplots(2, 3, figsize=(W / dpi, H / dpi), dpi=dpi)
    figure.set_facecolor(to_float(GROUND))
    return figure, axes


def draw_density(axis, title, distribution, limits, color):
    x = jp.linspace(*limits, 300)
    density = np.asarray(distribution.prob(x))
    x = np.asarray(x)
    axis.set_facecolor(to_float(GROUND))
    plot.fill_between(x, 0.0 * density, density, axis, to_float(color), 0.35)
    plot.line(x, density, axis, to_float(color), 1.5)
    axis.set_title(title, fontsize=9, color=to_float(INK))
    axis.set_yticks([])
    axis.tick_params(labelsize=7, colors=to_float(INK))
    for side in ["top", "right", "left"]:
        axis.spines[side].set_visible(False)


def draw_histogram(axis, samples, limits):
    kwargs = {"bins": 40, "range": limits, "density": True, "alpha": 0.5}
    axis.hist(np.asarray(samples), color=to_float(INK), **kwargs)


if __name__ == "__main__":
    description = "Draw the README paz.distributions figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="backend_distributions.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    figure = draw_densities(key, args.height, args.width)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
