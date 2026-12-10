# COCO val2017 image 257896, CC BY 2.0
import argparse

import numpy as np
import paz

from style import CORAL, DANDELION, GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample, to_uint8


def draw_face_keypoints(photo, corner, width, H, W):
    estimate = paz.applications.DetectFaceKeypointNet2D32(draw=False)
    boxes, all_keypoints = estimate(photo)
    image = paz.draw.boxes(np.array(photo), boxes, to_uint8(CORAL), 3)
    for keypoints in paz.to_numpy(all_keypoints).astype(int):
        image = draw_points(image, keypoints)
    image = crop_to_gallery(image, corner, width)
    return downsample(paz.image.normalize(image), (H, W))


def draw_points(image, points):
    for point in points:
        image = paz.draw.keypoint(image, point, to_uint8(DANDELION), 5)
    return image


if __name__ == "__main__":
    description = "Draw the README face keypoints gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_face_keypoints.png")
    args = parser.parse_args()
    args = load_coco_photo(257896), (64, 70), 320, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_face_keypoints(*args))
