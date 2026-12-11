import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import TEAL, INK, GALLERY_SIZE, to_float
from tile_inference import build_canvas

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from neals_funnel import build_noncentered_model, compute_noncentered


def draw_funnel(key, H, W, num_dims, num_points):
    keys = jax.random.split(key, 2)
    figure, axis = build_canvas(H, W)
    paz.utils.plot.set_limits(axis, x=(-8.5, 8.5), y=(-11.0, 11.0))
    model = build_noncentered_model(num_dims)
    v, x = sample_funnel(keys[0], model, compute_noncentered)
    indices = jax.random.choice(keys[1], v.size, (num_points,))
    v, x = v.ravel()[indices], x[..., 0].ravel()[indices]
    kwargs = {"s": 22, "alpha": 0.5, "linewidths": 0}
    axis.scatter(v, x, color=to_float(TEAL), **kwargs)
    draw_width(axis)
    return figure


def draw_width(axis):
    v_grid = jp.linspace(-9.0, 9.0, 200)
    width = np.asarray(1.96 * jp.exp(v_grid / 2))
    kwargs = {"color": to_float(INK), "linewidth": 4}
    axis.plot(np.asarray(v_grid), width, **kwargs)
    axis.plot(np.asarray(v_grid), -width, **kwargs)


def sample_funnel(key, model, get_funnel):
    tuner = paz.AdaptiveStepTuner(0.5)
    model.configure(num_chains=10, warmup=0.2, sigma=0.5, tuner=tuner)
    posterior = model.infer(key, {}, num_samples=20_000)
    return get_funnel(posterior.samples)


if __name__ == "__main__":
    description = "Draw the README Neal's funnel gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--num_dims", type=int, default=9)
    parser.add_argument("--num_points", type=int, default=3000)
    parser.add_argument("--output", default="gallery_funnel.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    sizes = (args.num_dims, args.num_points)
    figure = draw_funnel(key, args.height, args.width, *sizes)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
