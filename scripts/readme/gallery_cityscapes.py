# Predictions and ground truth for Cityscapes validation scenes, from the
# U-Net that `examples/semantic_segmentation` trains. No street photo is
# shown: the Cityscapes terms require anonymized images.
import argparse
from glob import glob

import jax.numpy as jp
import numpy as np
import paz
from paz.datasets import cityscapes

from style import GROUND, INK, GALLERY_SIZE
from style import downsample, tile_panels, to_uint8, draw_tag

# Official colors of the eight Cityscapes categories.
CATEGORY_COLORS = np.array([
    [0, 0, 0], [128, 64, 128], [70, 70, 70], [153, 153, 153],
    [107, 142, 35], [70, 130, 180], [220, 20, 60], [0, 0, 142]], np.uint8)


def draw_scenes(image_paths, weights_path, H, W):
    model = build_model(weights_path, 256)
    label_maps = []
    for image_path in image_paths:
        label_maps.extend(segment_scene(model, image_path))
    return draw_label_maps(label_maps, H, W)


def draw_label_maps(label_maps, H, W):
    # Rows of prediction and ground truth, then a band with the legend.
    panels = [draw_panel(label_map) for label_map in label_maps]
    panels[0] = draw_tag(panels[0], "prediction", (8, 8), to_uint8(INK), 0.9)
    panels[1] = draw_tag(panels[1], "ground truth", (8, 8), to_uint8(INK), 0.9)
    grid = tile_panels(np.stack(panels), (len(label_maps) // 2, 2))
    legend_height = H * grid.shape[1] // W - grid.shape[0]
    legend = draw_legend((legend_height, grid.shape[1]))
    image = np.concatenate([grid, legend], axis=0)
    return downsample(paz.image.normalize(image), (H, W))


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


def draw_panel(label_map):
    image = paz.image.resize(CATEGORY_COLORS[label_map], (320, 640), "nearest")
    return np.asarray(image)


def draw_legend(shape):
    canvas = np.full((*shape, 3), to_uint8(GROUND), np.uint8)
    names = cityscapes.get_class_names()
    W = shape[1] // 4
    for arg, (name, color) in enumerate(zip(names, CATEGORY_COLORS)):
        x_min = 20 + W * (arg % 4)
        y_min = 30 + (shape[0] // 2 - 10) * (arg // 4)
        corners = (x_min, y_min), (x_min + 50, y_min + 40)
        canvas = paz.draw.rectangle(canvas, *corners, color.tolist(), -1)
        origin = (x_min + 62, y_min + 33)
        canvas = paz.draw.text(canvas, name, origin, 1.1, to_uint8(INK), 2)
    return canvas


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
