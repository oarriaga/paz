import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import paz
from paz.datasets import fewsol
from paz.inference.latent_space import to_forward_samples, to_inverse_samples

from style import TEAL, GALLERY_SIZE, downsample

examples = Path(__file__).parents[2] / "examples" / "probabilistic_programming"
sys.path.append(str(examples))
from fit_ellipsoid import load_object_pointcloud, build_model


def draw_ellipsoid(H, W, concept, shot_arg, alpha):
    shot = fewsol.load(concept)[shot_arg]
    points, camera_to_plane = load_object_pointcloud(shot, 1.5, 0.01)
    center, axes = fit_ellipsoid(points)
    plane_to_camera = paz.SE3.invert(camera_to_plane)
    scale = paz.SE3.scaling(axes)
    transform = plane_to_camera @ paz.SE3.translation(center) @ scale
    color, depth = render_ellipsoid(transform, shot.image.shape[:2])
    is_hit = depth > 0.0
    is_outline = is_hit & ~paz.mask.erode(is_hit, 4)
    image = blend(paz.image.normalize(shot.image), color, alpha * is_hit)
    image = blend(image, TEAL, is_outline)
    return downsample(crop_around(image, is_hit, H / W), (H, W))


def blend(image, color, weights):
    weights = weights[..., None]
    return (1.0 - weights) * image + weights * color


def fit_ellipsoid(points):
    mean, stdv = paz.pointcloud.mean(points), paz.pointcloud.stdv(points)
    model = build_model(points, mean, stdv)
    data = jp.zeros(len(points))

    def compute_loss(sample):
        return -model.log_prob_inverse(sample, data)

    initial = model.latent_space.Sample(center=mean, axes=2.0 * stdv)
    initial = to_inverse_samples(model.latent_space, initial)
    linesearch = paz.optimization.armijo_linesearch(50)
    optimizer_args = (initial, compute_loss, 10.0, 150, 1e-2, 10, linesearch)
    parameters, _ = paz.optimizers.LBFGS(*optimizer_args)
    fit = to_forward_samples(model.latent_space, parameters)
    return fit.center, fit.axes


def render_ellipsoid(transform, shape):
    material = paz.graphics.Material(TEAL, 0.35, 0.8, 0.3)
    scene = paz.graphics.Scene([paz.graphics.Sphere(transform, material)])
    light = paz.graphics.PointLight(jp.ones(3), jp.array([0.5, 1.0, 0.5]))
    intrinsics = fewsol.get_intrinsics()
    args = (shape, intrinsics, jp.eye(4), scene, None, light, (1, 1), 4096)
    return jax.jit(paz.lock(paz.graphics.render, *args))()


def crop_around(image, mask, aspect_ratio):
    rows, columns = jp.nonzero(mask)
    height = int(2.2 * (rows.max() - rows.min()))
    width = int(height / aspect_ratio)
    H, W = mask.shape[:2]
    top = clamp(int(rows.mean()) - height // 2, 0, max(H - height, 0))
    left = clamp(int(columns.mean()) - width // 2, 0, max(W - width, 0))
    return image[top:top + height, left:left + width]


def clamp(value, low, high):
    return min(max(value, low), high)


if __name__ == "__main__":
    description = "Draw the README ellipsoid fitting gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--concept", type=int, default=19)
    parser.add_argument("--shot", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--output", default="gallery_ellipsoid.png")
    args = parser.parse_args()
    draw_args = (args.concept, args.shot, args.alpha)
    image = draw_ellipsoid(args.height, args.width, *draw_args)
    paz.image.write(args.output, image)
