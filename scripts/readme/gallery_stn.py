# Cluttered MNIST from github.com/daviddao/spatial-transformer-tensorflow
# (MIT License). Trains `examples/spatial_transformer_networks` briefly.
import argparse
import sys
import time
from pathlib import Path

import jax.numpy as jp
import keras
import numpy as np
import paz

from style import GROUND, CORAL, INK, GALLERY_SIZE
from style import downsample, tile_panels, to_uint8, draw_tag

EXAMPLE = Path(__file__).parents[2] / "examples/spatial_transformer_networks"
sys.path.append(str(EXAMPLE))
import cluttered_mnist


def draw_attention(num_epochs, num_rows, H, W):
    (x_train, y_train), _, (x_test, y_test) = cluttered_mnist.load()
    model = train(x_train, y_train, num_epochs)
    images = x_test[:2 * num_rows]
    labels = np.argmax(model.predict(images, verbose=0), axis=-1)
    print(f"{np.mean(labels == y_test[:len(images)].ravel()):.0%} right")
    transforms = predict_layer(model, "to_se2", images)
    crops = predict_layer(model, "bilinear_interpolation", images)
    panels = []
    for example in zip(images, transforms, crops, labels):
        panels.extend(draw_example(*example))
    panels = tile_panels(np.stack(panels), (num_rows, 4))
    return downsample(paz.image.normalize(panels), (H, W))


def draw_example(image, transform, crop, label):
    image = draw_region(colorize(image), transform)
    tag_args = str(label), (8, 8), to_uint8(CORAL), 1.2
    return image, draw_tag(colorize(crop), *tag_args)


def train(x_train, y_train, num_epochs):
    model = paz.models.STN((40, 40, 1), (28, 28), 10)
    model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
    y_train = keras.utils.to_categorical(y_train, 10)
    start = time.time()
    model.fit(x_train, y_train, 256, num_epochs, verbose=2)
    print(f"trained {num_epochs} epochs in {time.time() - start:.0f} s")
    return model


def predict_layer(model, name, images):
    layer_model = keras.Model(model.input, model.get_layer(name).output)
    return np.asarray(layer_model.predict(images, verbose=0))


def colorize(image):
    # Bright strokes on black become ink on the gallery ground.
    image = paz.image.resize(jp.asarray(image), (160, 160)).reshape(160, 160, 1)
    image = jp.clip(image, 0.0, 1.0)
    image = (1.0 - image) * GROUND + image * INK
    return paz.to_numpy(paz.image.denormalize(image))


def draw_region(image, transform):
    # The transform maps each output (row, column) to an input pixel.
    corners = np.array([[0, 0], [0, 39], [39, 39], [39, 0]], np.float32)
    rows_and_columns = corners @ transform[:2, :2].T + transform[:2, 2]
    points = (rows_and_columns[:, ::-1] * 4.0).astype(int)
    for point_A, point_B in zip(points, np.roll(points, 1, axis=0)):
        image = paz.draw.line(image, point_A, point_B, to_uint8(CORAL), 4)
    return image


if __name__ == "__main__":
    description = "Draw the README spatial transformer gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="gallery_stn.png")
    args = parser.parse_args()
    keras.utils.set_random_seed(args.seed)
    args = args.epochs, 3, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_attention(*args))
