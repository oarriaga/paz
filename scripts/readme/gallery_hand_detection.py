# COCO val2017 image 459662, CC BY 2.0
import argparse

import paz

from style import GALLERY_SIZE, load_coco_photo, downsample
from gallery_ssd import draw_detections


def draw_hands(photo, H, W):
    detect = paz.applications.SSD512HandDetection(draw=False)
    image = draw_detections(photo, *detect(photo), ["hand"])
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README hand detection gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_hand_detection.png")
    args = parser.parse_args()
    image = draw_hands(load_coco_photo(459662), args.height, args.width)
    paz.image.write(args.output, image)
