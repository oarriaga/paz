# Shared palette, sizes and framing of the README hero and area tiles.
import jax.numpy as jp
import paz
from keras.utils import get_file

GROUND = jp.array([0.96, 0.93, 0.87])
DANDELION = jp.array([0.98, 0.76, 0.18])
TEAL = jp.array([0.05, 0.42, 0.45])
CORAL = jp.array([0.94, 0.42, 0.36])
INK = jp.array([0.22, 0.29, 0.40])

HERO_SIZE = (640, 1600)
TILE_SIZE = (240, 320)
GALLERY_SIZE = (480, 640)
BORDER = 4

# COCO val2017 image 527427, CC BY 2.0
# (https://creativecommons.org/licenses/by/2.0/), photo by Flickr user
# TexasDarkHorse: https://www.flickr.com/photos/utahdarkhorse/3470619108
PHOTO_ID = 527427


def load_photo():
    return load_coco_photo(PHOTO_ID)


def load_coco_photo(image_id):
    filename = f"{image_id:012d}.jpg"
    url = "http://images.cocodataset.org/val2017/" + filename
    path = get_file(filename, url, cache_subdir="paz/images")
    return paz.image.load(path)


def downsample(image, shape):
    image = paz.image.resize(jp.clip(image, 0.0, 1.0), shape, "linear", True)
    return paz.image.denormalize(image)


def tile_panels(panels, grid):
    line = paz.to_numpy(paz.image.denormalize(0.9 * GROUND))
    return paz.draw.mosaic(paz.to_numpy(panels), grid, BORDER, line)


def to_uint8(color):
    return tuple(int(channel) for channel in paz.image.denormalize(color))


def to_float(color):
    return tuple(float(channel) for channel in color)
