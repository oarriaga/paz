# COCO val2017 image 409475, CC BY 2.0, photo by Flickr user Nick J Webb:
# https://www.flickr.com/photos/nickwebb/3404640306
import argparse

import paz

from style import GALLERY_SIZE, load_coco_photo, downsample
from tile_vision import estimate_people, draw_people


def draw_human_pose(photo, H, W):
    image = draw_people(paz.to_numpy(photo), estimate_people(photo))
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README 2D human pose gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_human_pose.png")
    args = parser.parse_args()
    image = draw_human_pose(load_coco_photo(409475), args.height, args.width)
    paz.image.write(args.output, image)
