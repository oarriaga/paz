# COCO val2017 image 137106, CC BY 2.0
import argparse

import numpy as np
import paz
from paz.datasets.hands import hand_links

from style import CORAL, TEAL, DANDELION, INK, GROUND, GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample, to_uint8


def draw_hand_poses(photo, corner, width, H, W):
    # The photo shows a right hand, which the model sees mirrored.
    options = {"right_hand": True, "draw": False}
    estimate = paz.applications.SSD512MinimalHandPose(**options)
    boxes, all_keypoints2D, all_keypoints3D = estimate(photo)
    image = np.array(photo)
    for keypoints2D in all_keypoints2D:
        image = draw_skeleton(image, np.array(keypoints2D).astype(int))
    image = crop_to_gallery(image, corner, width)
    return downsample(paz.image.normalize(image), (H, W))


def draw_skeleton(image, points):
    # Each finger owns four consecutive links and gets its own color.
    palette = [GROUND, CORAL, TEAL, DANDELION, INK]
    for link_arg, (parent, child) in enumerate(hand_links):
        color = to_uint8(palette[link_arg // 4])
        image = paz.draw.line(image, points[parent], points[child], color, 4)
    for point in points:
        image = paz.draw.keypoint(image, point, to_uint8(GROUND), 4)
    return image


if __name__ == "__main__":
    description = "Draw the README hand pose gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_hand_pose.png")
    args = parser.parse_args()
    args = load_coco_photo(137106), (180, 110), 360, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_hand_poses(*args))
