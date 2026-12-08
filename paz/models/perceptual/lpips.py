from collections import namedtuple

import jax
import jax.numpy as jp
import numpy as np
from keras import Model, ops
from keras.layers import Input, Conv2D, MaxPooling2D, ZeroPadding2D
from keras.utils import get_file

RELEASE_URL = "https://github.com/oarriaga/altamira-data/releases/download/v0.38"  # fmt: skip

Convolution = namedtuple("Convolution", ["filters", "size", "stride", "padding"])  # fmt: skip
Pooling = namedtuple("Pooling", ["size", "stride", "padding"])

# Each inner list ends at the ReLU whose features LPIPS compares.
ALEXNET_LEVELS = [
    [Convolution(64, 11, 4, 2)],
    [Pooling(3, 2, 0), Convolution(192, 5, 1, 2)],
    [Pooling(3, 2, 0), Convolution(384, 3, 1, 1)],
    [Convolution(256, 3, 1, 1)],
    [Convolution(256, 3, 1, 1)],
]
VGG16_LEVELS = [
    [Convolution(64, 3, 1, 1)] * 2,
    [Pooling(2, 2, 0)] + [Convolution(128, 3, 1, 1)] * 2,
    [Pooling(2, 2, 0)] + [Convolution(256, 3, 1, 1)] * 3,
    [Pooling(2, 2, 0)] + [Convolution(512, 3, 1, 1)] * 3,
    [Pooling(2, 2, 0)] + [Convolution(512, 3, 1, 1)] * 3,
]


def LPIPS(model):
    """Builds the LPIPS distance of Zhang et al. 2018 for image pairs.

    # Arguments
        model: `LPIPSAlexNet()` or `LPIPSVGG16()`.

    # Returns
        Jitted function `(image_0, image_1) -> distances`. Images are
        `(N, H, W, 3)` float RGB in `[0, 1]`; distances are `(N,)`. It is
        differentiable. The distance depends on the image resolution.
    """
    def compute(image_0, image_1):
        mask = jp.ones(image_0.shape[:3])
        return compute_distance(model, image_0, image_1, mask)

    return jax.jit(compute)


def MaskedLPIPS(model):
    """Builds an LPIPS distance averaged inside a mask.

    Each feature is weighted by the fraction of the pixels it sees that lie
    inside the mask. A feature near the mask edge still sees outside
    pixels, and a small mask covers few features at the deep levels.

    # Arguments
        model: `LPIPSAlexNet()` or `LPIPSVGG16()`.

    # Returns
        Jitted function `(image_0, image_1, mask) -> distances`. Images are
        `(N, H, W, 3)` float RGB in `[0, 1]`, mask is `(N, H, W)` and
        distances are `(N,)`.
    """
    def compute(image_0, image_1, mask):
        return compute_distance(model, image_0, image_1, mask)

    return jax.jit(compute)


def compute_distance(model, image_0, image_1, mask):
    mask = jp.asarray(mask, "float32")[..., None]
    distances, weights = model([image_0, image_1, mask])
    if min(distance.size for distance in distances) == 0:
        raise ValueError(f"Images are too small for {model.name}")
    levels = zip(distances, weights)
    return sum(weighted_mean(distance, weight) for distance, weight in levels)


def weighted_mean(distance, weight):
    total = jp.sum(weight * distance, axis=(1, 2, 3))
    return total / jp.sum(weight, axis=(1, 2, 3))


def LPIPSAlexNet(weights="pretrained", name="lpips_alex"):
    """LPIPS v0.1 with AlexNet features. Images need 31 pixels per side."""
    model = build_model(ALEXNET_LEVELS, name)
    load_weights(model, weights, "lpips_alex_v0.1_paz_jax.weights.h5")
    return model


def LPIPSVGG16(weights="pretrained", name="lpips_vgg"):
    """LPIPS v0.1 with VGG16 features. Images need 16 pixels per side."""
    model = build_model(VGG16_LEVELS, name)
    load_weights(model, weights, "lpips_vgg_v0.1_paz_jax.weights.h5")
    return model


def load_weights(model, weights, asset):
    if weights == "pretrained":
        URL, cache = f"{RELEASE_URL}/{asset}", "paz/models/lpips"
        weights = get_file(asset, URL, cache_subdir=cache)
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
