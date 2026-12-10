# COCO val2017 image 146489, CC BY 2.0
import argparse

import paz

from style import GALLERY_SIZE, load_coco_photo, downsample
from gallery_ssd import draw_detections


def draw_efficientdet(photo, H, W):
    detect = paz.applications.EFFICIENTDETD0COCO(score_thresh=0.9, draw=False)
    names = paz.datasets.labels("COCO_EFFICIENTDET")
    image = draw_detections(photo, *detect(photo), names)
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README EfficientDet detection gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_efficientdet.png")
    args = parser.parse_args()
    image = draw_efficientdet(load_coco_photo(146489), args.height, args.width)
    paz.image.write(args.output, image)
