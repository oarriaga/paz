# Cityscapes validation scenes (non-commercial terms, see the README credit)
# segmented by the U-Net that `examples/semantic_segmentation` trains.
import argparse
from glob import glob

import jax.numpy as jp
import numpy as np
import paz
from paz.datasets import cityscapes

from style import GALLERY_SIZE, downsample, tile_panels

# Official colors of the eight Cityscapes categories.
CATEGORY_COLORS = np.array([
    [0, 0, 0], [128, 64, 128], [70, 70, 70], [153, 153, 153],
    [107, 142, 35], [70, 130, 180], [220, 20, 60], [0, 0, 142]], np.uint8)


def draw_scenes(image_paths, weights_path, H, W):
    model = build_model(weights_path, 256)
    panels = []
    for image_path in image_paths:
        panels.extend(draw_scene(model, image_path))
    panels = tile_panels(np.stack(panels), (len(image_paths), 3))
    return downsample(paz.image.normalize(panels), (H, W))


def build_model(weights_path, size):
    num_classes = len(cityscapes.get_class_names())
    args = num_classes, (size, size, 3), None
    model = paz.models.UNET_VGG16(*args, activation="softmax")
    model.load_weights(weights_path)
    return model


def draw_scene(model, image_path):
    image = np.asarray(paz.image.load(image_path))
    shape = image.shape[:2]
    label = cityscapes.load_mask(cityscapes.to_label_path(image_path), shape)
    predicted = resize_labels(segment(model, image), shape)
    panels = [image, CATEGORY_COLORS[predicted], CATEGORY_COLORS[label]]
    return [crop_panel(panel) for panel in panels]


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


def crop_panel(panel):
    # The middle of the 2:1 frame in the gallery's 4:3 shape.
    H, W = panel.shape[:2]
    width = 4 * H // 3
    x_min = (W - width) // 2
    return paz.image.resize(panel[:, x_min:x_min + width], (240, 320))


def find_images(root, names):
    paths = []
    for name in names:
        paths.extend(glob(f"{root}/leftImg8bit/val/*/{name}_leftImg8bit.png"))
    return paths


if __name__ == "__main__":
    description = "Draw the README Cityscapes segmentation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--output", default="gallery_cityscapes.png")
    args = parser.parse_args()
    image_paths = find_images(args.root, args.scenes)
    args = image_paths, args.weights, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_scenes(*args))
