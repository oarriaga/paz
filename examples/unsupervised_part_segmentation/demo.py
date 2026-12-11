import argparse

import paz
import numpy as np
import matplotlib.pyplot as plt
from keras.utils import get_file

from dino import build_DINOv2, compute_DINOv2_features
from dino import compute_DINOv3_features
from model import (
    preprocess,
    compute_foreground_masks,
    compute_joint_features,
    project_features,
)
from pca import apply_PCA_K_means, cluster_features

# COCO val2017 photos of cats, CC BY 2.0.
COCO_URL = "http://images.cocodataset.org/val2017/"
COCO_CATS = ["000000284623.jpg", "000000094336.jpg", "000000255965.jpg",
             "000000343076.jpg"]


def download_cats():
    paths = []
    for name in COCO_CATS:
        paths.append(get_file(name, COCO_URL + name, cache_subdir="paz/images"))
    return paths


def build_DINOv3(name, crop_shape):
    builders = {
        "vits16": paz.models.DINOV3VITS,
        "vitb16": paz.models.DINOV3VITB,
        "vitl16": paz.models.DINOV3VITL,
    }
    return builders[name](input_shape=(*crop_shape, 3))


if __name__ == "__main__":
    description = "Unsupervised part segmentation"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--images", nargs="*", default=None)
    parser.add_argument("--H_patches", default=37, type=int)
    parser.add_argument("--W_patches", default=37, type=int)
    parser.add_argument("--cluster_dimension", default=20, type=int)
    parser.add_argument("--num_parts", default=5, type=int)
    parser.add_argument("--threshold", default=0.6, type=float)
    choices = ["dinov2_vitl14", "vits16", "vitb16", "vitl16"]
    parser.add_argument("--dino", default=choices[0], choices=choices)
    parser.add_argument("--mean", default=paz.image.rgb_IMAGENET_MEAN)
    parser.add_argument("--stdv", default=paz.image.rgb_IMAGENET_STDV)
    args = parser.parse_args()
    # DINOv2 cuts 14 pixel patches and DINOv3 16 pixel patches, so the
    # crop is a whole number of patches of the chosen backbone.
    patch_size = 14 if args.dino == "dinov2_vitl14" else 16
    crop_shape = (args.H_patches * patch_size, args.W_patches * patch_size)

    paths = download_cats() if args.images is None else args.images
    images = [paz.image.load(path) for path in paths]
    grid_images = [preprocess(image, crop_shape, 0, 1) for image in images]
    mosaic = paz.draw.mosaic(np.array(grid_images), border=5, background=0.0)
    paz.image.show(paz.image.denormalize(mosaic))

    print(f"Loading model: {args.dino}")
    if args.dino == "dinov2_vitl14":
        model = build_DINOv2(crop_shape)
        compute_features = paz.partial(compute_DINOv2_features, model)
    else:
        model = build_DINOv3(args.dino, crop_shape)
        compute_features = paz.partial(compute_DINOv3_features, model)

    print("Computing foreground masks...")
    model_args = compute_features, crop_shape, patch_size, args.mean, args.stdv
    masks = compute_foreground_masks(*model_args, args.threshold, images)

    print("Computing joint features...")
    feature_args = images, args.mean, args.stdv, crop_shape, patch_size
    joint_features = compute_joint_features(compute_features, *feature_args)

    print("Projecting features...")
    features = project_features(3, masks, joint_features)

    plt.imshow(paz.draw.mosaic(masks, (2, 2), 2, 0))
    plt.title("Foreground Masks")
    plt.show()

    plt.imshow(paz.draw.mosaic(features, (2, 2), 2, 0.0))
    plt.title("Projected Features")
    plt.show()

    print("Clustering features...")
    cluster = paz.partial(apply_PCA_K_means, args.cluster_dimension)
    clusters = cluster_features(cluster, args.num_parts, joint_features, masks)

    cluster_mosaic = paz.draw.mosaic(clusters, (2, 2), 2, background=0)
    plt.imshow(cluster_mosaic, cmap=plt.cm.Paired)
    plt.title("Clusters")
    plt.show()
