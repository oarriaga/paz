# Writes the predicted and ground truth label maps of Cityscapes validation
# scenes, in that order, for `gallery_cityscapes.py`.
import argparse
from glob import glob

import jax.numpy as jp
import numpy as np
import paz
from paz.datasets import cityscapes


def segment_scenes(image_paths, weights_path):
    model = build_model(weights_path, 256)
    label_maps = []
    for image_path in image_paths:
        label_maps.extend(segment_scene(model, image_path))
    return np.stack(label_maps).astype(np.uint8)


def build_model(weights_path, size):
    num_classes = len(cityscapes.get_class_names())
    args = num_classes, (size, size, 3), None
    model = paz.models.UNET_VGG16(*args, activation="softmax")
    model.load_weights(weights_path)
    return model


def segment_scene(model, image_path):
    image = np.asarray(paz.image.load(image_path))
    shape = image.shape[:2]
    label = cityscapes.load_mask(cityscapes.to_label_path(image_path), shape)
    return resize_labels(segment(model, image), shape), label


def segment(model, image):
    # Preprocessing as `examples/semantic_segmentation/demo_cityscapes.py`.
    mean = jp.array(paz.image.BGR_IMAGENET_MEAN)
    image = paz.image.resize_opencv(image, paz.image.get_input_size(model))
    image = paz.image.subtract_mean(paz.image.RGB_to_BGR(image), mean)
    masks = model(jp.expand_dims(paz.cast(image, "float32"), axis=0))
    return np.asarray(jp.argmax(masks[0], axis=-1))


def resize_labels(labels, shape):
    labels = paz.image.resize(labels[..., None], shape, "nearest")
    return np.asarray(labels)[..., 0].astype(int)


def find_images(root, names):
    paths = []
    for name in names:
        paths.extend(glob(f"{root}/leftImg8bit/val/*/{name}_leftImg8bit.png"))
    return paths



if __name__ == "__main__":
    description = "Segment Cityscapes scenes for the README gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--output", default="cityscapes_label_maps.npz")
    args = parser.parse_args()
    image_paths = find_images(args.root, args.scenes)
    label_maps = segment_scenes(image_paths, args.weights)
    np.savez_compressed(args.output, label_maps=label_maps)
