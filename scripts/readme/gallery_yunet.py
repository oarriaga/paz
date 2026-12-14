# COCO val2017 image 5001, CC BY 2.0
import argparse

import numpy as np
import paz

from style import CORAL, GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample, to_uint8


def draw_faces(photo, H, W):
    detect = paz.applications.DetectFacesYuNet(draw=False)
    boxes, scores = detect(photo)
    image = paz.draw.boxes(np.array(photo), boxes, to_uint8(CORAL), 3)
    image = crop_to_gallery(image, (0, 0), photo.shape[1])
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README YuNet face detection gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_yunet.png")
    args = parser.parse_args()
    args = load_coco_photo(5001), args.height, args.width
    paz.image.write(parser.parse_args().output, draw_faces(*args))
