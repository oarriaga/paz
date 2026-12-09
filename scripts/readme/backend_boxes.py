import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz.datasets import shapes

from style import GROUND, DANDELION, TEAL, CORAL, INK, tile_panels, to_uint8
from panels import compute_panel_shape, label

COLORS = [to_uint8(color) for color in [CORAL, TEAL, DANDELION, INK]]


def draw_boxes_figure(key, H, W):
    grid = (2, 4)
    panel_H, panel_W = compute_panel_shape(H, W, grid)
    image, boxes, class_args = sample_shapes(panel_H, panel_W)
    keys = jax.random.split(key, 2)
    proposals, owners = build_proposals(keys[0], boxes, panel_H, panel_W)
    kept = apply_NMS(proposals)
    pair = boxes[0], proposals[len(boxes), :4]
    panels = [
        label(draw(image, boxes, range(len(boxes)), 2), "ground truth"),
        label(draw(image, proposals[:, :4], owners, 1), "boxes.jitter"),
        label(draw(image, kept[:, :4], range(len(kept)), 2), "apply_NMS"),
        label(draw_IOU(image, *pair), "compute_IOU"),
    ]
    detections = build_detections(boxes, class_args, panel_H, panel_W)
    augment_keys = jax.random.split(keys[1], 4)
    for augment_key in augment_keys:
        augmented = draw_augmented(augment_key, image, detections)
        panels.append(label(augmented, "augment_detection"))
    return tile_panels(jp.stack(panels), grid)


def sample_shapes(H, W):
    np.random.seed(11)
    names = shapes.get_class_names()
    name_to_arg = paz.datasets.build_name_to_arg(names)
    arg_to_name = paz.datasets.build_arg_to_name(names)
    args = H, W, 0.0, 10, names, arg_to_name, name_to_arg
    image, class_args, boxes, _ = shapes.sample(*args)
    return image, jp.array(boxes, jp.float32), class_args


def build_proposals(key, boxes, H, W):
    keys = jax.random.split(key, 8)
    jitter = paz.lock(paz.boxes.jitter, H, W, (0.7, 1.3), (-12, 12))
    jittered = jax.vmap(jitter, (0, None))(keys, boxes)
    owners = jp.tile(jp.arange(len(boxes)), len(keys))
    jittered = jittered.reshape(-1, 4)
    scores = jax.vmap(compute_pair_IOU)(boxes[owners], jittered)
    return jp.concatenate([jittered, scores[:, None]], 1), owners


def compute_pair_IOU(box_A, box_B):
    return paz.boxes.compute_IOU(box_A, box_B[None])[0]


def apply_NMS(proposals):
    kept = paz.detection.apply_NMS(proposals, 0.3, len(proposals))
    return kept[kept[:, 4] != -1]


def draw(image, boxes, color_args, thickness):
    colors = [COLORS[int(arg) % len(COLORS)] for arg in color_args]
    boxes = np.asarray(boxes).astype(int)
    return paz.draw.boxes(image, boxes, colors, thickness)


def draw_IOU(image, box_A, box_B):
    image = draw(image, jp.stack([box_A, box_B]), [1, 0], 2)
    IOU = compute_pair_IOU(box_A, box_B)
    origin = (int(box_A[0]), max(int(box_A[1]) - 6, 12))
    message = f"IoU {float(IOU):.2f}"
    return paz.draw.text(image, message, origin, 0.45, (255, 255, 255), 1)


def build_detections(boxes, class_args, H, W):
    boxes = paz.boxes.normalize(boxes, H, W)
    class_args = jp.array(class_args, jp.float32)[:, None]
    return jp.concatenate([boxes, class_args], 1)


def draw_augmented(key, image, detections):
    mean = paz.image.denormalize(GROUND)
    args = key, jp.array(image), detections, mean
    augmented, detections = paz.detection.augment_detection(*args)
    augmented = paz.cast(jp.clip(augmented, 0, 255), jp.uint8)
    detections = detections[detections[:, 4] != -1]
    H, W = augmented.shape[:2]
    boxes = paz.boxes.denormalize(detections[:, :4], H, W)
    return draw(augmented, boxes, detections[:, 4], 2)


if __name__ == "__main__":
    description = "Draw the README paz.boxes and paz.detection figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="backend_boxes.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    image = draw_boxes_figure(key, args.height, args.width)
    paz.image.write(args.output, image)
