import argparse
import sys
from pathlib import Path

import jax
import numpy as np
import paz
from matplotlib.patches import Ellipse
from paz.inference.gmm.model import GMM

from style import DANDELION, TEAL, CORAL, INK, GALLERY_SIZE, to_float
from tile_inference import build_canvas

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from gaussian_mixture_model import sample_mixture_2D, sample_ring


def draw_mixtures(key, H, W, num_components):
    keys = jax.random.split(key, 4)
    kwargs = {"method": "em", "num_iters": 60}
    blobs = 0.14 * sample_mixture_2D(keys[0], 800) + np.array([-0.5, 0.15])
    ring = 0.2 * sample_ring(keys[1], 800) + np.array([0.66, 0.15])
    blobs_model = GMM(2, covariance="full").fit(keys[2], blobs, **kwargs)
    ring_model = GMM(num_components, covariance="full")
    ring_model = ring_model.fit(keys[3], ring, **kwargs)
    figure, axis = build_canvas(H, W)
    for samples, mixture in [(blobs, blobs_model), (ring, ring_model)]:
        draw_components(axis, mixture.components_distribution)
        samples = np.asarray(samples)
        kwargs = {"s": 5, "alpha": 0.6, "color": to_float(INK)}
        axis.scatter(samples[:, 0], samples[:, 1], linewidths=0, **kwargs)
    return figure


def draw_components(axis, components):
    means = np.asarray(components.loc)
    covariances = np.asarray(components.covariance())
    colors = [to_float(color) for color in [TEAL, CORAL, DANDELION]]
    for arg, (mean, covariance) in enumerate(zip(means, covariances)):
        values, vectors = np.linalg.eigh(covariance)
        angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        width, height = 4.0 * np.sqrt(values[::-1])
        color = colors[arg % len(colors)]
        ellipse = Ellipse(mean, width, height, angle=angle, color=color)
        axis.add_patch(ellipse)
        ellipse.set_alpha(0.45)


if __name__ == "__main__":
    description = "Draw the README Gaussian mixture gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_components", type=int, default=9)
    parser.add_argument("--output", default="gallery_mixture.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    figure = draw_mixtures(key, args.height, args.width, args.num_components)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(args.output, image)
