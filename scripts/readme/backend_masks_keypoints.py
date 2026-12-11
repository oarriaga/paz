import argparse

import jax.numpy as jp
import numpy as np
import paz
from paz.datasets import shapes

from style import GROUND, DANDELION, TEAL, CORAL, INK, BORDER, to_uint8
from style import load_photo, downsample
from panels import label
from gallery_matching import build_homography, warp

COLORS = [to_uint8(color) for color in [INK, CORAL, TEAL, DANDELION]]


def draw_figure(H, W):
    top_H = (H - BORDER) // 2
    top_W = (W - 2 * BORDER) // 3
    image, class_map = sample_shapes(top_H, top_W)
    photo = load_scene(top_H + 60)
    crop_W = (W - BORDER) // 2
    top = [
        label(draw_masks(class_map), "masks_to_colors"),
        label(draw_mask_boxes(image, class_map), "mask.to_box"),
        label(draw_keypoints(photo[:top_H, :top_W]), "find_local_maxima"),
    ]
    matches, num_matches = draw_matches(top_H, crop_W, 60)
    message = f"applications.MatchXFeat: {num_matches} matches, 60 drawn"
    bottom = label(matches, message)
    top = join(top, 1, top_H)[:, :bottom.shape[1]]
    return join([top, bottom], 0, bottom.shape[1])


def join(images, axis, size):
    shape = (size, BORDER, 3) if axis == 1 else (BORDER, size, 3)
    line = np.full(shape, to_uint8(0.9 * GROUND), np.uint8)
    pieces = [images[0]]
    for image in images[1:]:
        pieces.extend([line, image])
    return np.concatenate(pieces, axis=axis)


def sample_shapes(H, W):
    np.random.seed(29)
    names = shapes.get_class_names()
    name_to_arg = paz.datasets.build_name_to_arg(names)
    arg_to_name = paz.datasets.build_arg_to_name(names)
    args = H, W, 0.0, 10, names, arg_to_name, name_to_arg
    image, _, _, masks = shapes.sample(*args)
    return image, masks[..., 0]


def draw_mask_boxes(image, class_map):
    boxes, colors = [], []
    for class_value in np.unique(class_map)[1:]:
        boxes.append(paz.mask.to_box(jp.array(class_map), class_value))
        colors.append(COLORS[class_value])
    boxes = np.asarray(jp.stack(boxes))
    return paz.draw.boxes(image, boxes, colors, 2)


def draw_masks(class_map):
    colors = [to_uint8(GROUND)] + COLORS[1:]
    return paz.draw.masks_to_colors(class_map, colors).astype(np.uint8)


def load_scene(H):
    photo = paz.image.normalize(load_photo())
    W = int(H * photo.shape[1] / photo.shape[0])
    return paz.to_numpy(downsample(photo, (H, W)))


def detect(image, num_points):
    gray = paz.image.rgb_to_gray(paz.image.normalize(image))[..., 0]
    gradients = paz.image.apply_sobel(gray)
    strength = jp.linalg.norm(gradients, axis=-1)
    maxima = paz.features.find_local_maxima(strength, 15) & (strength > 0)
    border = jp.zeros_like(maxima).at[8:-8, 8:-8].set(True)
    scores = jp.where(maxima & border, strength, 0.0).ravel()
    arguments = jp.argsort(scores)[::-1][:num_points]
    rows, columns = jp.unravel_index(arguments, strength.shape)
    return jp.stack([columns, rows], 1), gray


def draw_keypoints(image):
    points, _ = detect(image, 60)
    colors = [COLORS[2]] * len(points)
    return paz.draw.keypoints(image, np.asarray(points), colors, 4)


def draw_matches(H, W, num_lines):
    image_A = paz.to_numpy(load_photo())
    homography = build_homography(0.12, 1.2, (320.0, 240.0))
    image_B = warp(image_A, homography)
    match = paz.applications.MatchXFeat(draw=False)
    keypoints_A, keypoints_B = map(paz.to_numpy, match(image_A, image_B))
    selected = np.random.default_rng(0).permutation(len(keypoints_A))
    selected = selected[:num_lines]
    scale = np.array([W, H]) / np.array(image_A.shape[1::-1])
    image_A = paz.to_numpy(resize(image_A, H, W))
    image_B = paz.to_numpy(resize(image_B, H, W))
    points_A = keypoints_A[selected] * scale
    points_B = keypoints_B[selected] * scale
    args = image_A, image_B, points_A, points_B
    return paz.draw.matches(*args, COLORS[3], 1), len(keypoints_A)


def resize(image, H, W):
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README masks, keypoints and matches figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output", default="backend_masks_keypoints.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_figure(args.height, args.width))
