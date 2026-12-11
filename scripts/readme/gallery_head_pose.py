# COCO val2017 image 389812, CC BY 2.0
import argparse

import numpy as np
import paz
from paz.applications.pose_estimators import build_head_corners
from paz.applications.pose_estimators import draw_boxes3D

from style import CORAL, GALLERY_SIZE
from style import load_coco_photo, crop_to_gallery, downsample, to_uint8


def draw_head_poses(photo, corner, width, H, W):
    camera = paz.Camera()
    camera.intrinsics = camera.intrinsics_from_HFOV(40, photo.shape)
    cube = paz.to_numpy(build_head_corners())
    draw = paz.lock(draw_boxes3D, cube, camera, to_uint8(CORAL), 4, 6)
    estimate = paz.applications.HeadPoseKeypointNet2D32(camera, draw=draw)
    poses, image = estimate(np.array(photo))
    image = crop_to_gallery(image, corner, width)
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README head pose gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_head_pose.png")
    args = parser.parse_args()
    args = load_coco_photo(389812), (160, 0), 400, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_head_poses(*args))
