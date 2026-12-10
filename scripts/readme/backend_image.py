import argparse

import jax
import jax.numpy as jp
import paz

from style import load_photo, downsample, tile_panels
from panels import compute_panel_shape, label


def draw_augmentations(key, H, W):
    grid = (3, 3)
    shape = compute_panel_shape(H, W, grid)
    photo = downsample(paz.image.normalize(load_photo()), shape)
    keys = jax.random.split(key, 5)
    brightness = paz.image.random_brightness(keys[0], photo, 60)
    contrast = paz.image.random_contrast(keys[1], photo, 1.5, 1.6)
    saturation = paz.image.random_saturation(keys[2], photo, 1.8, 1.9)
    color = paz.image.random_color_transform(keys[4], photo)
    panels = [
        (photo, "input"),
        (brightness, "random_brightness"),
        (contrast, "random_contrast"),
        (saturation, "random_saturation"),
        (paz.image.random_hue(keys[3], photo, 0.15), "random_hue"),
        (color, "random_color_transform"),
        (blur(photo), "apply_gaussian_blur"),
        (rotate(photo, 0.3), "rotate"),
        (paz.image.flip_left_right(photo), "flip_left_right"),
    ]
    panels = [label(image, name) for image, name in panels]
    return tile_panels(jp.stack(panels), grid)


def blur(image):
    blurred = paz.image.apply_gaussian_blur(image, 7, 1.5)
    return paz.cast(blurred, jp.uint8)


def rotate(image, angle):
    rotated = paz.image.rotate(image, angle, mode="constant", cval=0.0)
    return paz.cast(rotated, jp.uint8)


if __name__ == "__main__":
    description = "Draw the README paz.image backend figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", default="backend_image.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    image = draw_augmentations(key, args.height, args.width)
    paz.image.write(args.output, image)
