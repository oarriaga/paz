# COCO val2017 image 520531, CC BY 2.0, photo by Flickr user tachyondecay:
# https://www.flickr.com/photos/tachyondecay/4340091694
import argparse

import numpy as np
import paz

from style import DANDELION, TEAL, CORAL, GROUND, INK, GALLERY_SIZE
from style import load_coco_photo, downsample, to_uint8


def draw_segments(photo, points, H, W):
    segment = paz.applications.SAMHieraSmall21(draw=False)
    colors = [to_uint8(color) for color in [CORAL, TEAL, DANDELION]]
    class_map = np.zeros(photo.shape[:2], "int32")
    for point_arg, point in enumerate(points):
        masks, scores = segment(photo, points=[point], labels=[1])
        class_map[masks[int(np.argmax(scores))]] = point_arg + 1
    overlay = paz.draw.overlay_masks(photo, class_map, [(0, 0, 0)] + colors)
    image = np.where(class_map[..., None] > 0, overlay, photo)
    for point in points:
        image = paz.draw.keypoint(image, point, to_uint8(GROUND), 9)
        image = paz.draw.keypoint(image, point, to_uint8(INK), 5)
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README promptable segmentation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_segmentation.png")
    args = parser.parse_args()
    points = [(360, 260), (560, 420), (90, 110)]
    args = load_coco_photo(520531), points, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_segments(*args))
