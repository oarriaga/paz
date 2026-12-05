# COCO val2017 image 7574, CC BY 2.0, photo by Flickr user phandcp:
# https://www.flickr.com/photos/conradpeter/6924897347
import argparse

import paz
from paz.applications.depth_estimators import preprocess_batch
from paz.models.foundation.depth_anything3.pretrained import download_weights

from style import GROUND, DANDELION, TEAL, INK, GALLERY_SIZE
from style import load_coco_photo, downsample
from tile_foundation import estimate_depth, compute_nearness, color_ramp
from tile_foundation import split_diagonally


def draw_depth(photo, H, W):
    pixels = preprocess_batch(photo, 518)
    depth = estimate_depth(pixels, download_weights("da3_mono_large"))
    nearness = compute_nearness(depth)[..., None]
    nearness = paz.image.resize(nearness, photo.shape[:2], "cubic", True)
    depth = color_ramp(nearness[..., 0], [INK, TEAL, DANDELION, GROUND])
    image = split_diagonally(paz.image.normalize(photo), depth)
    return downsample(image, (H, W))


if __name__ == "__main__":
    description = "Draw the README depth estimation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_depth.png")
    args = parser.parse_args()
    image = draw_depth(load_coco_photo(7574), args.height, args.width)
    paz.image.write(args.output, image)
