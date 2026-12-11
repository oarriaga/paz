import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz import distributions as pzd

from style import TEAL, CORAL, GALLERY_SIZE, to_float
from tile_inference import build_canvas

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from lotka_volterra_ode import Likelihood
from lotka_volterra_ode import compute_initial_values, load_lynx_hare


def draw_populations(key, H, W, num_chains, num_years):
    keys = jax.random.split(key, 2)
    years, data = load_lynx_hare()
    times = jp.arange(float(len(years)))
    posterior = infer_posterior(keys[0], data, times, num_chains)
    predictions = posterior.sample(keys[1], 1000).y[:, :num_years + 1]
    low, high = jp.percentile(predictions, jp.array([10, 90]), axis=0)
    mean = predictions.mean(axis=0)
    times, data = np.asarray(times[:num_years + 1]), data[:num_years + 1]
    figure, axis = build_canvas(H, W)
    top = 1.1 * float(jp.maximum(data.max(), high.max()))
    limits = {"x": (-0.6, num_years + 0.6), "y": (-0.06 * top, top)}
    paz.utils.plot.set_limits(axis, **limits)
    for column, color in enumerate([CORAL, TEAL]):
        band = (np.asarray(low[:, column]), np.asarray(high[:, column]))
        axis.fill_between(times, *band, color=to_float(color), alpha=0.25)
        kwargs = {"color": to_float(color), "linewidth": 4.0}
        axis.plot(times, np.asarray(mean[:, column]), **kwargs)
        kwargs = {"s": 110, "color": to_float(color), "zorder": 3}
        axis.scatter(times, np.asarray(data[:, column]), **kwargs)
    return figure


def infer_posterior(key, data, times, num_chains):
    model = build_model(times)
    init = compute_initial_values(data, 10.0, 0.4)
    shape = (num_chains,)
    init = jax.tree.map(lambda x: jp.broadcast_to(x, shape + x.shape), init)
    tuner = paz.AdaptiveCovarianceTuner(0.01, 500, 10)
    model.configure(num_chains=num_chains, warmup=0.2, tuner=tuner)
    kwargs = {"num_samples": 5_000, "init": init, "space": "fwd"}
    return model.infer(key, data, **kwargs)


def build_model(times):
    positive = paz.bijectors.Exp()
    z_init_prior = pzd.LogNormal(jp.full(2, jp.log(10.0)), 1.0)
    z_init = paz.Prior(z_init_prior, positive, "z_init")
    theta_loc = jp.array([1.0, 0.05, 1.0, 0.05])
    theta_scale = jp.array([0.5, 0.05, 0.5, 0.05])
    theta_prior = pzd.TruncatedNormal(theta_loc, theta_scale, 0.0, jp.inf)
    theta = paz.Prior(theta_prior, positive, "theta")
    sigma = paz.Prior(pzd.LogNormal(jp.full(2, -1.0), 1.0), positive, "sigma")
    y = paz.Observable(Likelihood(times), name="y")(z_init, theta, sigma)
    return paz.PGM([z_init, theta, sigma], [y], "lotka_volterra")


if __name__ == "__main__":
    description = "Draw the README predator-prey gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_chains", type=int, default=32)
    parser.add_argument("--num_years", type=int, default=30)
    parser.add_argument("--output", default="gallery_lotka_volterra.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    sizes = (args.num_chains, args.num_years)
    figure = draw_populations(key, args.height, args.width, *sizes)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
