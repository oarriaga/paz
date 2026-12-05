import argparse

import jax.numpy as jp
import paz
from paz.applications.depth_estimators import preprocess_batch
from paz.models.foundation.depth_anything3.pretrained import download_weights
from paz.models.foundation.dinov2.models import DINOv2LargeFeatures

from style import GROUND, DANDELION, TEAL, CORAL, INK, TILE_SIZE
from style import load_photo, downsample


def draw_depth_and_features(image, H, W):
    pixels = preprocess_batch(image, 518)
    weights_path = download_weights("da3_mono_large")
    shape = (2 * H, 2 * W)
    depth = compute_nearness(estimate_depth(pixels, weights_path))
    depth = paz.image.resize(depth[..., None], shape, "cubic", True)
    features = extract_features(pixels, weights_path)
    features = smooth(compute_first_component(features), shape)
    depth = color_ramp(depth[..., 0], [INK, TEAL, DANDELION, GROUND])
    features = color_ramp(features[..., 0], [INK, CORAL, DANDELION, GROUND])
    return downsample(split_diagonally(depth, features), (H, W))


def estimate_depth(pixels, weights_path):
    model = paz.models.DepthAnything3MonoLarge(pixels.shape[1:])
    model.load_weights(weights_path)
    return model.predict_on_batch(pixels)[0][0]


def extract_features(pixels, weights_path):
    model = DINOv2LargeFeatures(pixels.shape[1:], out_layers=(23,))
    # The encoder is a prefix of the depth model, whose head is skipped.
    model.load_weights(weights_path, skip_mismatch=True)
    return model.predict_on_batch(pixels)[0]


def compute_nearness(depth):
    # Equalizing spreads the far tent wall over the ramp instead of one hue.
    ranks = jp.argsort(jp.argsort(-depth.ravel()))
    return (ranks / (depth.size - 1)).reshape(depth.shape)


def compute_first_component(features):
    tokens = features.reshape(-1, features.shape[-1])
    component = paz.PCA.transform(tokens, paz.PCA.fit(tokens, 1))
    component = scale_by_percentiles(component)
    return component.reshape(*features.shape[:2], 1)


def smooth(image, shape):
    # Resampling to fewer tokens first hides the per-token noise.
    image = paz.image.resize(image, (26, 26), "linear", True)
    image = paz.image.resize(image, shape, "cubic", True)
    return jp.clip(image, 0.0, 1.0)


def color_ramp(x, colors):
    colors = jp.stack(colors)
    stops = jp.linspace(0.0, 1.0, len(colors))
    channels = [jp.interp(x, stops, channel) for channel in colors.T]
    return jp.stack(channels, axis=-1)


def scale_by_percentiles(x):
    low, high = jp.percentile(x, jp.array([2.0, 98.0]), axis=0)
    return jp.clip((x - low) / (high - low), 0.0, 1.0)


def split_diagonally(image_A, image_B):
    # The cut runs between the table on the left and the person.
    H, W = image_A.shape[:2]
    y, x = jp.mgrid[0:H, 0:W]
    distance = x - W * (0.6 - 0.2 * y / H)
    image = jp.where((distance < 0)[..., None], image_A, image_B)
    is_line = (jp.abs(distance) < 3.0)[..., None]
    return jp.where(is_line, GROUND, image)


if __name__ == "__main__":
    description = "Draw the README foundation models tile"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=TILE_SIZE[1])
    parser.add_argument("--height", type=int, default=TILE_SIZE[0])
    parser.add_argument("--output", default="tile_foundation.png")
    args = parser.parse_args()
    image = draw_depth_and_features(load_photo(), args.height, args.width)
    paz.image.write(args.output, image)
