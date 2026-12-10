import argparse
import sys
from pathlib import Path

import h5py
import jax.numpy as jp
import keras
import matplotlib.pyplot as plt
import numpy as np

import paz
from paz.models.clustering.kmeans import move_centers_to_means
from paz.models.clustering.kmeans import assign_to_nearest

sys.path.append(str(Path(__file__).parents[2] / "scripts" / "readme"))
from style import GROUND, DANDELION, TEAL, CORAL, INK
from style import tile_panels, to_uint8, to_float

CLASS_NAMES = ["plane", "auto", "bird", "cat", "deer"]
CLASS_NAMES += ["dog", "frog", "horse", "ship", "truck"]
IMAGE_SIZE = 136
CAPTION_SIZE = 22
HEADER_SIZE = 34
INK_RGB = to_uint8(INK)
INK_FLOAT = to_float(INK)


def load_scores(filepath):
    with h5py.File(filepath, "r") as read_file:
        scores = read_file["evaluations"][..., 0]
    return scores


def compute_action(scores):
    return scores.sum(axis=0)


def draw_figure(images, class_args, scores, H, W, num_columns):
    action = compute_action(scores)
    order = np.argsort(action)
    hardest = order[::-1][:2 * num_columns]
    easiest = order[:num_columns]
    args = (images, class_args, action)
    hard_grid = pad_width(draw_grid(*args, hardest, (2, num_columns)), W)
    easy_grid = pad_width(draw_grid(*args, easiest, (1, num_columns)), W)
    hard_header = draw_header("hardest test samples: label and action", W)
    easy_header = draw_header("easiest test samples", W)
    parts = [hard_header, hard_grid, easy_header, easy_grid]
    plot_H = H - sum(len(part) for part in parts)
    parts.append(draw_clusters(scores, action, plot_H, W))
    return np.concatenate(parts, axis=0)


def draw_grid(images, class_args, action, sample_args, grid):
    panels = []
    for sample_arg in sample_args:
        class_name = CLASS_NAMES[class_args[sample_arg]]
        caption = f"{class_name} {action[sample_arg]:.2f}"
        panels.append(draw_sample(images[sample_arg], caption))
    return tile_panels(jp.array(panels), grid)


def draw_sample(image, caption):
    image = paz.image.resize(image / 255.0, (IMAGE_SIZE, IMAGE_SIZE))
    image = paz.to_numpy(paz.image.denormalize(jp.clip(image, 0.0, 1.0)))
    strip = build_strip(CAPTION_SIZE, IMAGE_SIZE)
    point = (6, CAPTION_SIZE - 6)
    strip = paz.draw.text(strip, caption, point, 0.5, INK_RGB, 1)
    return np.concatenate([image, strip], axis=0)


def draw_header(message, W):
    header = build_strip(HEADER_SIZE, W)
    point = (16, HEADER_SIZE - 10)
    return paz.draw.text(header, message, point, 0.65, INK_RGB, 1)


def pad_width(image, W):
    left = (W - image.shape[1]) // 2
    right = W - image.shape[1] - left
    H = len(image)
    parts = [build_strip(H, left), image, build_strip(H, right)]
    return np.concatenate(parts, axis=1)


def build_strip(H, W):
    return np.full((H, W, 3), to_uint8(GROUND), np.uint8)


def cluster_curves(scores, action):
    curves = jp.array(scores.T)
    order = np.argsort(action)
    # seed from an easy, a median and a hard curve to keep runs repeatable
    seed_args = order[[len(order) // 20, len(order) // 2, -len(order) // 100]]
    weights = jp.ones(len(curves))
    centers = move_centers_to_means(curves, weights, curves[seed_args], 50)
    counts = assign_to_nearest(curves, weights, centers).sum(axis=0)
    order = np.argsort(centers.sum(axis=1))
    return paz.to_numpy(centers[order]), paz.to_numpy(counts[order])


def draw_clusters(scores, action, H, W):
    centers, counts = cluster_curves(scores, action)
    figure, axis = build_axis(H, W)
    epochs = np.arange(1, len(scores) + 1)
    names = ["easy", "medium", "hard"]
    colors = [TEAL, DANDELION, CORAL]
    for center, count, name, color in zip(centers, counts, names, colors):
        distances = np.sum((scores.T - center) ** 2, axis=1)
        closest = np.argsort(distances)[:3]
        axis.plot(epochs, scores[:, closest], color=to_float(color), alpha=0.5)
        axis.plot(epochs, center, color=to_float(color), linewidth=2.5)
        label = f"  {name} ({int(count)})"
        axis.text(epochs[-1], center[-1], label, color=to_float(color))
    return render(figure)


def build_axis(H, W):
    dpi = 100
    # matplotlib truncates the pixel size; the half pixel avoids losing one
    size = ((W + 0.5) / dpi, (H + 0.5) / dpi)
    figure, axis = plt.subplots(figsize=size, dpi=dpi)
    figure.set_facecolor(to_float(GROUND))
    axis.set_facecolor(to_float(GROUND))
    axis.set_position([0.06, 0.16, 0.86, 0.76])
    axis.set_xlabel("epoch", color=INK_FLOAT)
    axis.set_ylabel("test cross-entropy", color=INK_FLOAT)
    axis.tick_params(colors=INK_FLOAT)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    return figure, axis


def render(figure):
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
    plt.close(figure)
    return image


if __name__ == "__main__":
    description = "Show the CIFAR10 test samples ranked by action score"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scores", default="experiments/scores.hdf5")
    parser.add_argument("--output", default="action_scores.png")
    parser.add_argument("--num_columns", default=9, type=int)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=960, type=int)
    args = parser.parse_args()
    scores = load_scores(args.scores)
    images, labels = keras.datasets.cifar10.load_data()[1]
    class_args = labels[: scores.shape[1], 0]
    figure_args = (images, class_args, scores, args.height, args.width)
    paz.image.write(args.output, draw_figure(*figure_args, args.num_columns))
