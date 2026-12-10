# COCO val2017 image 132796, CC BY 2.0; boxes from its COCO annotations.
import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import CORAL, TEAL, INK, GALLERY_SIZE
from style import load_coco_photo, downsample, tile_panels, to_uint8
from style import draw_tag

def draw_augmentations(key, photo, boxes, num_rows, num_cols, H, W):
    panel_shape = (H // num_rows, W // num_cols)
    image = paz.image.resize(photo, panel_shape)
    detections = normalize(jp.array(boxes, jp.float32), *photo.shape[:2])
    mean = jp.asarray(paz.image.RGB_IMAGENET_MEAN, jp.float32)
    augment = jax.jit(paz.detection.augment_detection)
    original = draw_boxes(image, detections)
    panels = [draw_tag(original, "input", (6, 6), to_uint8(INK), 0.9)]
    for key in jax.random.split(key, num_rows * num_cols - 1):
        panels.append(draw_boxes(*augment(key, image, detections, mean)))
    panels = tile_panels(np.stack(panels), (num_rows, num_cols))
    return downsample(paz.image.normalize(panels), (H, W))


def normalize(detections, H, W):
    scale = jp.array([W, H, W, H, 1.0])
    return detections / scale


def draw_boxes(image, detections):
    H, W = image.shape[:2]
    image = np.array(image).astype(np.uint8)
    colors = [to_uint8(CORAL), to_uint8(TEAL)]
    detections = np.array(detections)
    # Boxes that the crop removed come back as rows of -1.
    for detection in detections[detections[:, 4] >= 0]:
        box = (detection[:4] * np.array([W, H, W, H])).astype(int)
        color = colors[int(detection[4])]
        image = paz.draw.box(image, box.tolist(), color, 4)
    return image


if __name__ == "__main__":
    description = "Draw the README detection augmentation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="gallery_augmentation.png")
    args = parser.parse_args()
    # The crop has the shape of a panel of the two by three grid.
    photo = load_coco_photo(132796)[:, 200:580]
    # Corners in pixels of the crop and a class: 0 person, 1 elephant.
    boxes = [[91, 68, 203, 400, 0], [201, 61, 348, 246, 0],
             [0, 186, 380, 420, 1]]
    key = jax.random.PRNGKey(args.seed)
    args = key, photo, boxes, 2, 3, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_augmentations(*args))
