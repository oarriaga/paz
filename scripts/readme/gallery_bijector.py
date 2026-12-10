import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz import distributions as pzd

from style import DANDELION, TEAL, CORAL, GALLERY_SIZE, to_float
from tile_inference import build_canvas


def draw_bijector(key, H, W, num_samples, num_steps):
    source = pzd.Normal(0.0, 1.0)
    target = pzd.LogNormal(0.4, 0.6)
    affine = [paz.bijectors.Shift(0.0), paz.bijectors.Scale(1.0)]
    bijector = paz.bijectors.Chain([paz.bijectors.Exp()] + affine)
    prior = paz.Prior(source, bijector, "z")
    kwargs = {"num_samples": num_samples, "num_steps": num_steps}
    fitted = prior.fit_bijector(key, target, **kwargs)
    before = pzd.TransformedDistribution(source, bijector)
    after = pzd.TransformedDistribution(source, fitted.bijector)
    x = jp.linspace(0.001, 5.0, 400)
    figure, axis = build_canvas(H, W)
    paz.utils.plot.set_limits(axis, x=(-0.1, 5.1), y=(-0.03, 0.82))
    grid, density = np.asarray(x), np.asarray(target.prob(x))
    axis.fill_between(grid, 0.0, density, color=to_float(TEAL), alpha=0.35)
    kwargs = {"linewidth": 6, "solid_capstyle": "round"}
    axis.plot(grid, np.asarray(before.prob(x)), color=to_float(CORAL), **kwargs)
    after = np.asarray(after.prob(x))
    axis.plot(grid, after, "--", color=to_float(DANDELION), **kwargs)
    return figure


if __name__ == "__main__":
    description = "Draw the README bijector fitting gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num_samples", type=int, default=5000)
    parser.add_argument("--num_steps", type=int, default=5000)
    parser.add_argument("--output", default="gallery_bijector.png")
    args = parser.parse_args()
    key = jax.random.PRNGKey(args.seed)
    sizes = (args.num_samples, args.num_steps)
    figure = draw_bijector(key, args.height, args.width, *sizes)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
