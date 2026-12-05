# COCO val2017 image 286553, CC BY 2.0, photo by Flickr user MollySVH:
# https://www.flickr.com/photos/18472724@N00/4252543190
import argparse

import numpy as np
import paz

from style import DANDELION, TEAL, CORAL, INK, GALLERY_SIZE
from style import load_coco_photo, downsample, to_uint8

PALETTE = [CORAL, TEAL, DANDELION, INK]


def draw_detections(photo, H, W):
    detect = paz.applications.DetectRFDETRMedium(0.5, draw=False)
    boxes, labels, scores = detect(photo)
    names = ["0"] + paz.datasets.labels("COCO_EFFICIENTDET")
    classes = sorted(set(paz.to_numpy(labels).tolist()))
    boxes = paz.to_numpy(boxes).astype(int)
    labels = paz.to_numpy(labels)
    colors = [PALETTE[classes.index(label) % len(PALETTE)] for label in labels]
    colors = [to_uint8(color) for color in colors]
    image = paz.draw.boxes(np.array(photo), boxes, colors, 3)
    # Labels go on top so later boxes do not cross earlier names.
    for box, label, color in zip(boxes, labels, colors):
        image = draw_label(image, box, names[label], color)
    return downsample(paz.image.normalize(image), (H, W))


def draw_label(image, box, name, color):
    x_min, y_min = box[:2]
    corner = (x_min + 10 * len(name) + 6, max(y_min - 18, 0))
    image = paz.draw.rectangle(image, (x_min, y_min), corner, color, -1)
    origin = (x_min + 3, max(y_min - 5, 13))
    return paz.draw.text(image, name, origin, 0.5, (255, 255, 255), 1)


if __name__ == "__main__":
    description = "Draw the README object detection gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_detection.png")
    args = parser.parse_args()
    image = draw_detections(load_coco_photo(286553), args.height, args.width)
    paz.image.write(args.output, image)
