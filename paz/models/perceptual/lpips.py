"""Learned Perceptual Image Patch Similarity (LPIPS), version 0.1.

Reference: Zhang, Isola, Efros, Shechtman and Wang, "The Unreasonable
Effectiveness of Deep Features as a Perceptual Metric", CVPR 2018.

The weights are converted with `port_weights.py` from `lpips==0.1.4`,
https://github.com/richzhang/PerceptualSimilarity, released under the
BSD-2-Clause license, Copyright (c) 2018 Richard Zhang, Phillip Isola,
Alexei A. Efros, Eli Shechtman, Oliver Wang. The AlexNet and VGG16 features
are the torchvision weights trained on ImageNet.
"""
from collections import namedtuple

import jax
import jax.numpy as jp
import numpy as np
from keras import Model, ops
from keras.layers import Input, Conv2D, MaxPooling2D, ZeroPadding2D
from keras.utils import get_file

Convolution = namedtuple("Convolution", "filters size stride padding")
Pooling = namedtuple("Pooling", "size stride padding")


def LPIPSAlexNet(weights="pretrained"):
    """Builds the LPIPS distance of Zhang et al. 2018 with AlexNet features.

    # Returns
        Jitted function `(image_0, image_1) -> distances`. Images are
        `(N, H, W, 3)` float RGB in `[0, 1]` with at least 31 pixels per
        side; distances are `(N,)`. It is differentiable. The distance
        depends on the image resolution.
    """
    return build_distance(LPIPSAlexNetModel(weights))


def LPIPSVGG16(weights="pretrained"):
    """Same as `LPIPSAlexNet` with VGG16 features and 16 pixels per side.

    On GPU the first call at 480x640 takes about 20 seconds and 16 GiB,
    because XLA searches for the fastest convolution. Setting
    `XLA_FLAGS=--xla_gpu_autotune_level=0` avoids both, but each call then
    takes about a second.
    """
    return build_distance(LPIPSVGG16Model(weights))


def MaskedLPIPSAlexNet(weights="pretrained"):
    """Builds an AlexNet LPIPS distance averaged inside a mask.

    Each feature is weighted by the fraction of the pixels it sees that lie
    inside the mask. A feature near the mask edge still sees outside
    pixels, and a small mask covers few features at the deep levels.

    # Returns
        Jitted function `(image_0, image_1, mask) -> distances`. Images are
        as in `LPIPSAlexNet` and the mask is `(N, H, W)`. An empty mask
        gives `nan`.
    """
    return build_masked_distance(LPIPSAlexNetModel(weights))


def MaskedLPIPSVGG16(weights="pretrained"):
    """Same as `MaskedLPIPSAlexNet` with VGG16 features."""
    return build_masked_distance(LPIPSVGG16Model(weights))


def build_distance(model):
    def compute(image_0, image_1):
        mask = jp.ones(image_0.shape[:3])
        return compute_distance(model, image_0, image_1, mask)

    return jax.jit(compute)


def build_masked_distance(model):
    def compute(image_0, image_1, mask):
        return compute_distance(model, image_0, image_1, mask)

    return jax.jit(compute)


def compute_distance(model, image_0, image_1, mask):
    mask = jp.asarray(mask, "float32")[..., None]
    distances, weights = model([image_0, image_1, mask])
    if 0 in distances[-1].shape[1:3]:
        raise ValueError("Images are too small for the network")
    levels = zip(distances, weights)
    return sum(weighted_mean(distance, weight) for distance, weight in levels)


def weighted_mean(distance, weight):
    total = jp.sum(weight * distance, axis=(1, 2, 3))
    return total / jp.sum(weight, axis=(1, 2, 3))


def LPIPSAlexNetModel(weights="pretrained", name="lpips_alex"):
    # Each inner list ends at the ReLU whose features LPIPS compares.
    levels = [
        [Convolution(64, 11, 4, 2)],
        [Pooling(3, 2, 0), Convolution(192, 5, 1, 2)],
        [Pooling(3, 2, 0), Convolution(384, 3, 1, 1)],
        [Convolution(256, 3, 1, 1)],
        [Convolution(256, 3, 1, 1)],
    ]
    model = build_model(levels, name)
    load_weights(model, weights, "lpips_alex_v0.1_paz_jax.weights.h5")
    return model


def LPIPSVGG16Model(weights="pretrained", name="lpips_vgg"):
    pooling = Pooling(2, 2, 0)
    levels = [
        [Convolution(64, 3, 1, 1)] * 2,
        [pooling] + [Convolution(128, 3, 1, 1)] * 2,
        [pooling] + [Convolution(256, 3, 1, 1)] * 3,
        [pooling] + [Convolution(512, 3, 1, 1)] * 3,
        [pooling] + [Convolution(512, 3, 1, 1)] * 3,
    ]
    model = build_model(levels, name)
    load_weights(model, weights, "lpips_vgg_v0.1_paz_jax.weights.h5")
    return model


def load_weights(model, weights, asset):
    if weights == "pretrained":
        repository = "https://github.com/oarriaga/altamira-data"
        URL = f"{repository}/releases/download/v0.38/{asset}"
        weights = get_file(asset, URL, cache_subdir="paz/models/lpips")
    if weights is not None:
        model.load_weights(weights)


def build_model(levels, name):
    image_0, image_1 = Input((None, None, 3)), Input((None, None, 3))
    mask = Input((None, None, 1))
    x_0, x_1, weight = scale_image(image_0), scale_image(image_1), mask
    distances, weights, names = [], [], build_convolution_names()
    for level_arg, level in enumerate(levels, 1):
        for window in level:
            layer = build_layer(window, names)
            x_0, x_1 = apply(layer, x_0, window), apply(layer, x_1, window)
            weight = pool_mask(weight, window)
        distances.append(compare(x_0, x_1, f"linear_{level_arg}"))
        weights.append(weight)
    return Model([image_0, image_1, mask], [distances, weights], name=name)


def scale_image(image):
    shift = np.array([-0.030, -0.088, -0.188], "float32")
    scale = np.array([0.458, 0.448, 0.450], "float32")
    return (2.0 * image - 1.0 - shift) / scale


def build_convolution_names():
    return (f"conv_{arg}" for arg in range(1, 14))


def build_layer(window, names):
    if isinstance(window, Convolution):
        kwargs = {"strides": window.stride, "activation": "relu"}
        layer = Conv2D(window.filters, window.size, name=next(names), **kwargs)
    else:
        layer = MaxPooling2D(window.size, window.stride)
    return layer


def apply(layer, x, window):
    # Explicit padding: Keras "same" pads strided windows unevenly.
    return layer(ZeroPadding2D(window.padding)(x))


def pool_mask(mask, window):
    """Fraction of each window's real (unpadded) pixels inside the mask."""
    args = (window.size, window.stride, "valid")
    inside = ops.average_pool(ZeroPadding2D(window.padding)(mask), *args)
    real = ZeroPadding2D(window.padding)(ops.ones_like(mask))
    return inside / ops.average_pool(real, *args)


def compare(x_0, x_1, name):
    difference = (unit_normalize(x_0) - unit_normalize(x_1)) ** 2
    return Conv2D(1, 1, use_bias=False, name=name)(difference)


def unit_normalize(x):
    norm = ops.sqrt(ops.sum(x**2, axis=-1, keepdims=True))
    return x / (norm + 1e-10)
