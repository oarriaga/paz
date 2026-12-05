# COCO val2017 image 13659, CC BY 2.0, photo by Flickr user angusgr:
# https://www.flickr.com/photos/angusgr/5987177856
import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import DANDELION, TEAL, CORAL, GROUND, GALLERY_SIZE
from style import load_coco_photo, downsample, to_uint8


def draw_matches(photo, H, W, num_lines):
    image_A = photo[120:360]
    image_B = warp(photo, build_homography(0.12, 1.25, (330.0, 235.0)))
    image_B = image_B[120:360]
    match = paz.applications.MatchXFeat(draw=False)
    keypoints_A, keypoints_B = map(paz.to_numpy, match(image_A, image_B))
    gap = 8
    canvas = np.concatenate([image_A, stripe(gap), image_B], axis=0)
    selected = np.random.default_rng(0).permutation(len(keypoints_A))
    palette = [to_uint8(color) for color in [CORAL, TEAL, DANDELION]]
    for arg in selected[:num_lines]:
        point_A = keypoints_A[arg].astype(int)
        point_B = keypoints_B[arg].astype(int) + np.array([0, 240 + gap])
        color = palette[arg % len(palette)]
        canvas = paz.draw.line(canvas, point_A, point_B, color, 2)
        canvas = paz.draw.keypoint(canvas, point_A, color, 3)
        canvas = paz.draw.keypoint(canvas, point_B, color, 3)
    print(f"{len(keypoints_A)} matches")
    return downsample(paz.image.normalize(canvas), (H, W))


def stripe(gap):
    return np.full((gap, 640, 3), to_uint8(GROUND), np.uint8)


def build_homography(angle, scale, center):
    cosine, sine = scale * jp.cos(angle), scale * jp.sin(angle)
    x, y = center
    shift = jp.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])
    rotate = jp.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0, 0, 1]])
    perspective = jp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [3e-4, 0, 1]])
    return shift @ rotate @ perspective @ jp.linalg.inv(shift)


def warp(image, homography):
    H, W = image.shape[:2]
    y, x = jp.mgrid[0:H, 0:W]
    points = jp.stack([x.ravel(), y.ravel(), jp.ones(H * W)])
    source = jp.linalg.inv(homography) @ points
    source = source[:2] / source[2]
    coordinates = [source[1].reshape(H, W), source[0].reshape(H, W)]
    image = jp.asarray(image, jp.float32)
    channels = [sample(image[..., arg], coordinates) for arg in range(3)]
    return np.asarray(jp.stack(channels, axis=-1)).astype(np.uint8)


def sample(channel, coordinates):
    return jax.scipy.ndimage.map_coordinates(channel, coordinates, 1, "nearest")


if __name__ == "__main__":
    description = "Draw the README feature matching gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--num_lines", type=int, default=60)
    parser.add_argument("--output", default="gallery_matching.png")
    args = parser.parse_args()
    args = load_coco_photo(13659), args.height, args.width, args.num_lines
    paz.image.write(parser.parse_args().output, draw_matches(*args))
