# Trains the U-Net of `examples/semantic_segmentation/train.py` for a few
# epochs on its synthetic shapes, since no trained weights are hosted.
import argparse
import sys
import time
from pathlib import Path

import jax.numpy as jp
import keras
import numpy as np
import paz
from paz.datasets import shapes

from style import GROUND, CORAL, TEAL, DANDELION, GALLERY_SIZE
from style import downsample, tile_panels, to_uint8

EXAMPLE = Path(__file__).parents[2] / "examples/semantic_segmentation"
sys.path.append(str(EXAMPLE))
from train import ShapesSequence


def draw_segmentations(num_samples, num_epochs, num_rows, H, W):
    size = 128
    num_classes = len(shapes.get_class_names()) + 1
    images, _, _, masks = shapes.load(size, size, 0.3, 3, num_samples)
    model = train(images, masks, num_classes, size, num_epochs)
    test_images = shapes.load(size, size, 0.3, 3, 2 * num_rows)[0]
    panels = []
    for image in test_images:
        panels.extend([image, draw_class_map(segment(model, image))])
    panels = tile_panels(np.stack(panels), (num_rows, 4))
    return downsample(paz.image.normalize(panels), (H, W))


def train(images, masks, num_classes, size, num_epochs):
    args = num_classes, (size, size, 3), "imagenet"
    model = paz.models.UNET_VGG16(*args, activation="softmax")
    model.compile(keras.optimizers.Adam(0.001), loss=paz.losses.dice)
    data = ShapesSequence(images, masks, num_classes, 5)
    start = time.time()
    model.fit(data, epochs=num_epochs, verbose=2)
    print(f"trained {num_epochs} epochs in {time.time() - start:.0f} s")
    return model


def segment(model, image):
    mean = jp.array(paz.image.BGR_IMAGENET_MEAN)
    image = paz.image.RGB_to_BGR(image)
    image = paz.cast(paz.image.subtract_mean(image, mean), "float32")
    masks = model(jp.expand_dims(image, axis=0))
    return np.asarray(jp.argmax(masks[0], axis=-1))


def draw_class_map(class_map):
    colors = [GROUND, CORAL, TEAL, DANDELION]
    colors = np.array([to_uint8(color) for color in colors], np.uint8)
    return colors[class_map]


if __name__ == "__main__":
    description = "Draw the README U-Net segmentation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="gallery_unet.png")
    args = parser.parse_args()
    keras.utils.set_random_seed(args.seed)
    args = args.num_samples, args.epochs, 3, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_segmentations(*args))
