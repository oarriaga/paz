import argparse

import jax
import jax.numpy as jp
import paz

from style import GROUND, load_photo, downsample, tile_panels
from panels import compute_panel_shape, label
from hero import build_matte


def draw_operations(key, H, W):
    grid = (3, 4)
    shape = compute_panel_shape(H, W, grid)
    photo = load_square_photo(shape)
    keys = jax.random.split(key, 8)
    rendered, mask = render_object(shape)
    brightness = paz.image.random_brightness(keys[0], photo, 80)
    contrast = paz.image.random_contrast(keys[1], photo, 1.8, 2.2)
    saturation = paz.image.random_saturation(keys[2], photo, 2.5, 3.0)
    color = paz.image.random_color_transform(keys[5], photo)
    panels = [
        label(photo, "input"),
        label(brightness, "random_brightness"),
        label(contrast, "random_contrast"),
        label(saturation, "random_saturation"),
        label(paz.image.random_hue(keys[3], photo, 0.3), "random_hue"),
        label(color, "random_color_transform"),
        label(blur(photo), "apply_gaussian_blur"),
        label(rotate(photo, 0.5), "rotate"),
        label(paz.image.flip_left_right(photo), "flip_left_right"),
        label(compute_edges(photo), "apply_sobel"),
        label(rendered, "rendered object"),
        label(randomize(keys[4], rendered, mask), "randomize_rendered"),
    ]
    return tile_panels(jp.stack(panels), grid)


def load_square_photo(shape):
    photo = load_photo()
    size = min(photo.shape[:2])
    photo = paz.image.crop_center(photo, size, size)
    return downsample(paz.image.normalize(photo), shape)


def blur(image):
    blurred = paz.image.apply_gaussian_blur(image, 15, 4.0)
    return paz.cast(blurred, jp.uint8)


def rotate(image, angle):
    rotated = paz.image.rotate(image, angle, mode="constant", cval=235.0)
    return paz.cast(rotated, jp.uint8)


def compute_edges(image):
    gray = paz.image.rgb_to_gray(paz.image.normalize(image))
    gradients = paz.image.apply_sobel(gray)
    magnitude = jp.linalg.norm(gradients, axis=-1, keepdims=True)
    magnitude = jp.clip(magnitude / jp.quantile(magnitude, 0.98), 0.0, 1.0)
    return paz.image.denormalize(1.0 - magnitude).repeat(3, -1)


def render_object(shape):
    intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 4, *shape)
    pose = paz.SE3.view_transform(*build_view())
    rotation = paz.SE3.rotation_y(0.6) @ paz.SE3.rotation_x(0.4)
    cube = paz.graphics.Cube(rotation, build_matte(0.9 * GROUND))
    light = paz.graphics.PointLight(jp.ones(3), jp.array([3.0, 4.0, 5.0]))
    scene = paz.graphics.Scene([cube])
    args = shape, intrinsics, pose, scene, None, light, (1, 1), 2**12
    image, depth = jax.jit(paz.lock(paz.graphics.render, *args))()
    image = paz.image.denormalize(jp.clip(image, 0.0, 1.0))
    return image, (depth > 0.0).astype(jp.float32)


def build_view():
    eye = jp.array([0.0, 0.0, 5.0])
    return eye, jp.zeros(3), jp.array([0.0, 1.0, 0.0])


def randomize(key, image, mask):
    return paz.image.randomize_rendered_image(key, image, mask)


if __name__ == "__main__":
    description = "Draw the README paz.image backend figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="backend_image.png")
    args = parser.parse_args()
    key = jax.random.key(args.seed)
    image = draw_operations(key, args.height, args.width)
    paz.image.write(args.output, image)
