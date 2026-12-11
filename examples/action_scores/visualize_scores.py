import argparse

import h5py
import jax.numpy as jp
import keras
import matplotlib.pyplot as plt
import numpy as np

import paz
from paz.models.clustering.kmeans import move_centers_to_means
from paz.models.clustering.kmeans import assign_to_nearest

GROUND = (245, 237, 222)
INK = (56, 74, 102)
MARGIN = 8
BORDER = 4


def load_scores(filepath):
    with h5py.File(filepath, "r") as read_file:
        scores = read_file["evaluations"][..., 0]
    return scores


def compute_action(scores):
    return scores.sum(axis=0)


def draw_figure(images, class_args, action, H, W, num_columns):
    order = np.argsort(action)
    image_size = (W - 2 * MARGIN - (num_columns - 1) * BORDER) // num_columns
    args = (images, class_args, action, image_size, W)
    hardest = draw_row(*args, order[::-1][:num_columns], "hardest")
    easiest = draw_row(*args, order[:num_columns], "easiest")
    rows = np.concatenate([hardest, easiest], axis=0)
    return np.concatenate([rows, build_strip(H - len(rows), W)], axis=0)


def draw_row(images, class_args, action, image_size, W, sample_args, title):
    class_names = ["plane", "auto", "bird", "cat", "deer"]
    class_names += ["dog", "frog", "horse", "ship", "truck"]
    panels = []
    for sample_arg in sample_args:
        class_name = class_names[class_args[sample_arg]]
        caption = f"{class_name} {format_action(action[sample_arg])}"
        panels.append(draw_sample(images[sample_arg], caption, image_size))
    line = np.array([220, 213, 200], np.uint8)
    grid = paz.draw.mosaic(np.array(panels), (1, len(panels)), BORDER, line)
    return np.concatenate([draw_header(title, W), pad_width(grid, W)])


def format_action(action):
    if action < 10.0:
        text = f"{action:.2f}"
    else:
        text = f"{action:.0f}"
    return text


def draw_sample(image, caption, image_size):
    shape = (image_size, image_size)
    image = paz.image.resize(image / 255.0, shape, "cubic")
    image = paz.to_numpy(paz.image.denormalize(jp.clip(image, 0.0, 1.0)))
    caption_size = 52
    strip = build_strip(caption_size, image_size)
    point = (6, caption_size - 16)
    strip = paz.draw.text(strip, caption, point, 0.95, INK, 2)
    return np.concatenate([image, strip], axis=0)


def draw_header(message, W):
    header_size = 52
    header = build_strip(header_size, W)
    point = (MARGIN + 6, header_size - 14)
    return paz.draw.text(header, message, point, 1.1, INK, 2)


def pad_width(image, W):
    left = (W - image.shape[1]) // 2
    right = W - image.shape[1] - left
    H = len(image)
    parts = [build_strip(H, left), image, build_strip(H, right)]
    return np.concatenate(parts, axis=1)


def build_strip(H, W):
    return np.full((H, W, 3), GROUND, np.uint8)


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
    colors = [(13, 107, 115), (250, 194, 46), (240, 107, 92)]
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
    axis.set_xlabel("epoch", color=to_float(INK))
    axis.set_ylabel("test cross-entropy", color=to_float(INK))
    axis.tick_params(colors=to_float(INK))
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    return figure, axis


def to_float(color):
    return tuple(channel / 255.0 for channel in color)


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
    parser.add_argument("--curves_output", default="action_curves.png")
    parser.add_argument("--num_columns", default=6, type=int)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=640, type=int)
    args = parser.parse_args()
    scores = load_scores(args.scores)
    action = compute_action(scores)
    images, labels = keras.datasets.cifar10.load_data()[1]
    class_args = labels[: scores.shape[1], 0]
    figure_args = (images, class_args, action, args.height, args.width)
    paz.image.write(args.output, draw_figure(*figure_args, args.num_columns))
    curves = draw_clusters(scores, action, 480, args.width)
    paz.image.write(args.curves_output, curves)
