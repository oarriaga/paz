# COCO val2017 images 284623, 94336, 255965, 343076, 166277 and 58111,
# CC BY 2.0. Runs `examples/unsupervised_part_segmentation` with DINOv2.
import argparse
import sys
from pathlib import Path

import numpy as np
import paz

from style import GROUND, CORAL, TEAL, DANDELION, INK, GALLERY_SIZE
from style import load_coco_photo, downsample, tile_panels, to_uint8

EXAMPLE = Path(__file__).parents[2] / "examples/unsupervised_part_segmentation"
sys.path.append(str(EXAMPLE))
from dino import build_DINOv2, compute_DINOv2_features
from model import preprocess, compute_foreground_masks
from model import compute_joint_features
from pca import apply_PCA_K_means, cluster_features


def draw_parts(photos, num_parts, threshold, H, W):
    crop_shape = (518, 518)
    mean, stdv = paz.image.rgb_IMAGENET_MEAN, paz.image.rgb_IMAGENET_STDV
    model = build_DINOv2(crop_shape)
    compute = paz.partial(compute_DINOv2_features, model)
    args = compute, crop_shape, 14, mean, stdv
    masks = compute_foreground_masks(*args, threshold, photos)
    features_args = photos, mean, stdv, crop_shape, 14
    features = compute_joint_features(compute, *features_args)
    cluster = paz.partial(apply_PCA_K_means, 20)
    parts = cluster_features(cluster, num_parts, features, masks)
    panels = []
    for photo, part_map in zip(photos, parts):
        panels.append(crop_photo(photo, crop_shape))
        panels.append(draw_part_map(part_map[..., 0].astype(int)))
    panels = tile_panels(np.stack(panels), (len(photos) // 2, 4))
    return downsample(paz.image.normalize(panels), (H, W))


def crop_photo(photo, crop_shape):
    photo = paz.image.denormalize(preprocess(photo, crop_shape, 0.0, 1.0))
    return paz.to_numpy(paz.image.resize(photo, (160, 160)))


def draw_part_map(part_map):
    colors = [GROUND, CORAL, TEAL, DANDELION, INK]
    colors = np.array([to_uint8(color) for color in colors], np.uint8)
    image = colors[part_map]
    return paz.to_numpy(paz.image.resize(image, (160, 160), "nearest"))


if __name__ == "__main__":
    description = "Draw the README unsupervised part segmentation image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--num_parts", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default="gallery_part_segmentation.png")
    args = parser.parse_args()
    image_ids = [284623, 94336, 255965, 343076, 166277, 58111]
    photos = [load_coco_photo(image_id) for image_id in image_ids]
    args = photos, args.num_parts, args.threshold, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_parts(*args))

