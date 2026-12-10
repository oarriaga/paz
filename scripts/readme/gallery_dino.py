# COCO val2017 image 446522, CC BY 2.0
import argparse

import numpy as np
import paz
from paz.applications.depth_estimators import preprocess_batch
from paz.models.foundation.depth_anything3.pretrained import download_weights

from style import GROUND, DANDELION, CORAL, INK, GALLERY_SIZE
from style import load_coco_photo, downsample, tile_panels
from tile_foundation import extract_features, compute_first_component
from tile_foundation import smooth, color_ramp


def draw_features(photo, H, W):
    pixels = preprocess_batch(photo, 518)
    features = extract_features(pixels, download_weights("da3_mono_large"))
    features = smooth(compute_first_component(features), photo.shape[:2])
    features = color_ramp(features[..., 0], [INK, CORAL, DANDELION, GROUND])
    features = paz.to_numpy(paz.image.denormalize(features))
    image = tile_panels(np.stack([np.array(photo), features]), (1, 2))
    return downsample(paz.image.normalize(image), (H, W))


if __name__ == "__main__":
    description = "Draw the README DINOv2 features gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_dino.png")
    args = parser.parse_args()
    # Each panel is half of the gallery: two units wide and three tall.
    photo = load_coco_photo(446522)[:, 26:453]
    image = draw_features(photo, args.height, args.width)
    paz.image.write(args.output, image)
