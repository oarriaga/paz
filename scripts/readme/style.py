# Shared palette, sizes and framing of the README hero and area tiles.
import cv2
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


def crop_to_gallery(image, corner, width):
    # Crops the gallery's 3:4 shape so that resizing does not stretch it.
    x_min, y_min = corner
    height = width * GALLERY_SIZE[0] // GALLERY_SIZE[1]
    return image[y_min:y_min + height, x_min:x_min + width]


def downsample(image, shape):
    image = paz.image.resize(jp.clip(image, 0.0, 1.0), shape, "linear", True)
    return paz.image.denormalize(image)


def tile_panels(panels, grid):
    line = paz.to_numpy(paz.image.denormalize(0.9 * GROUND))
    return paz.draw.mosaic(paz.to_numpy(panels), grid, BORDER, line)


def draw_tag(image, message, corner, color, scale):
    # Thick white text on a filled box stays legible at 280 pixels wide.
    text_args = message, cv2.FONT_HERSHEY_DUPLEX, scale, 2
    (width, height), baseline = cv2.getTextSize(*text_args)
    # Tags near the right edge move left to stay inside the image.
    x_min = min(corner[0], image.shape[1] - width - 10)
    y_min = corner[1]
    corner = (x_min, y_min)
    x_max, y_max = x_min + width + 10, y_min + height + baseline + 8
    image = paz.draw.rectangle(image, corner, (x_max, y_max), color, -1)
    origin = (x_min + 5, y_max - baseline - 3)
    return paz.draw.text(image, message, origin, scale, (255, 255, 255), 2)


def draw_tagged_box(image, box, message, color):
    x_min, y_min = int(box[0]), int(box[1])
    image = paz.draw.box(image, [int(value) for value in box], color, 5)
    # A box touching the top edge carries its tag inside instead.
    if y_min >= 38:
        corner = (max(x_min - 2, 0), y_min - 38)
    else:
        corner = (x_min + 2, y_min + 2)
    return draw_tag(image, message, corner, color, 1.0)


def to_uint8(color):
    return tuple(int(channel) for channel in paz.image.denormalize(color))


def to_float(color):
    return tuple(float(channel) for channel in color)
