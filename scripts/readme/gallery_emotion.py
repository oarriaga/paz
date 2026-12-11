# COCO val2017 image 389812, CC BY 2.0
import argparse

import numpy as np
import paz

from style import CORAL, GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample, to_uint8
from style import draw_tagged_box


def draw_emotions(photo, corner, width, H, W):
    classify = paz.applications.DetectMiniXceptionFER(draw=False)
    names = paz.datasets.labels("FER")
    boxes, labels, scores = classify(photo)
    image = np.array(photo)
    for box, label, score in zip(boxes, labels, scores):
        message = f"{names[int(label)]} {100 * float(score):.0f}%"
        image = draw_tagged_box(image, box, message, to_uint8(CORAL))
    image = crop_to_gallery(image, corner, width)
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README emotion classification gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_emotion.png")
    args = parser.parse_args()
    args = load_coco_photo(389812), (110, 20), 512, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_emotions(*args))
