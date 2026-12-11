# COCO val2017 image 198641, CC BY 2.0
import argparse

import numpy as np
import paz

from style import CORAL, TEAL, DANDELION, INK, GALLERY_SIZE
from style import load_coco_photo, downsample, to_uint8
from style import draw_tagged_box


def draw_ssd(photo, H, W):
    detect = paz.applications.SSD512COCO(draw=False)
    names = paz.datasets.labels("COCO")
    image = draw_detections(photo, *detect(photo), names)
    return downsample(paz.image.normalize(image), (H, W))


def draw_detections(photo, boxes, labels, scores, names):
    palette = [to_uint8(color) for color in [CORAL, TEAL, DANDELION, INK]]
    classes = sorted(set(paz.to_numpy(labels).tolist()))
    image = np.array(photo)
    for box, label, score in zip(*map(paz.to_numpy, (boxes, labels, scores))):
        color = palette[classes.index(label) % len(palette)]
        message = f"{names[label]} {100 * score:.0f}%"
        image = draw_tagged_box(image, box, message, color)
    return image


if __name__ == "__main__":
    description = "Draw the README SSD detection gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_ssd.png")
    args = parser.parse_args()
    image = draw_ssd(load_coco_photo(198641), args.height, args.width)
    paz.image.write(args.output, image)
