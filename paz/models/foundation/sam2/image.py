"""Segment objects in a single image with SAM 2.

Encode the image once, then segment as many prompts as needed::

    model = paz.sam2.image.compile_encoder(paz.models.SAMHieraSmall21())
    encoding = paz.sam2.image.encode(model, image)
    box = [x_min, y_min, x_max, y_max]
    mask, score = paz.sam2.image.segment(encoding, box=box)
    point = dict(points=[[x, y]], labels=[1])
    masks, scores = paz.sam2.image.segment_candidates(encoding, **point)

``encode`` runs the heavy image encoder; every call after it is cheap. The
encoder runs uncompiled, which is slow and needs much more memory, unless the
model went through ``compile_encoder`` first.

A prompt says which object is meant: ``points`` with one label each (1 on the
object, 0 off it), a ``box``, or both. Points are ``(x, y)`` and boxes
``(x_min, y_min, x_max, y_max)``, in pixels of the original image.

``segment`` returns one mask; use it when the prompt is clear, such as a box or
several points. One point can be ambiguous (a button, the shirt, or the
person), so ``segment_candidates`` returns three masks to choose from. Masks
are boolean at the size of the original image, and a score is the model's own
estimate of the mask's quality (its overlap with the true object).

``decode`` returns the values behind both. Its low-resolution logits can be
passed back as ``mask``, one ``(256, 256)`` array, to refine a result.
"""
from collections import namedtuple

import jax
import jax.numpy as jp

import paz
from paz.models.foundation.sam2.preprocessing import preprocess_image
from paz.models.foundation.sam2.preprocessing import transform_coords
from paz.models.foundation.sam2.preprocessing import transform_boxes
from paz.models.foundation.sam2.prompt_encoder import dense_positional_encoding
from paz.models.foundation.sam2.prompt_encoder import MASK_INPUT

FEATURES = ["image_embed", "high_res_0", "high_res_1", "image_pe", "size"]
Features = namedtuple("Features", FEATURES)
Encoding = namedtuple("Encoding", ["model", "features"])


def compile_encoder(model):
    """Returns the model with its image encoder compiled by `jax.jit`.

    Every image is resized to 1024x1024 before the encoder, so it compiles once
    for all image sizes. Compiled, it also frees intermediate results early and
    needs much less memory. The outputs are those of the original model.
    """
    # Unlike `__call__`, a lambda also accepts an already compiled encoder.
    encoder = jax.jit(lambda pixels: model.image_encoder(pixels))
    return model._replace(image_encoder=encoder)


def encode(model, image):
    """Runs the image encoder once, for any number of prompts.

    # Arguments
    - `model`: SAM 2 model, preferably from `compile_encoder`.
    - `image`: RGB image of shape `(H, W, 3)` with values in `[0, 255]`.

    # Returns
    `Encoding` to pass to `segment`, `segment_candidates` or `decode`.
    """
    pixels = jp.expand_dims(preprocess_image(image), 0)
    embedding, high_res_0, high_res_1, _ = model.image_encoder(pixels)
    image_pe = dense_positional_encoding(model.point_encoder)
    image_pe = jp.expand_dims(image_pe, 0)
    size = image.shape[:2]
    features = Features(embedding, high_res_0, high_res_1, image_pe, size)
    return Encoding(model, features)


def segment(encoding, points=None, labels=None, box=None, mask=None):
    """Segments the object that the prompt describes.

    Always returns the decoder's first mask. `paz.sam2.video` instead chooses
    among all four and yields logits, so the two are not interchangeable.

    # Arguments
    - `encoding`: `Encoding` of the image, from `encode`.
    - `points`: `(num_points, 2)` pixel coordinates `(x, y)`.
    - `labels`: `(num_points,)`, 1 for a point on the object and 0 off it.
    - `box`: `(x_min, y_min, x_max, y_max)` in pixels.
    - `mask`: `(256, 256)` low-resolution logits of a previous `decode`.

    # Returns
    Boolean mask of shape `(H, W)` and its scalar score.
    """
    masks, scores, _ = decode(encoding, points, labels, box, mask)
    # The decoder is trained to put its answer to a clear prompt first.
    return masks[0] > 0.0, scores[0]


def decode(encoding, points=None, labels=None, box=None, mask=None):
    """Computes the logits of the decoder's four masks.

    Takes the arguments of `segment`. Mask 0 is the one `segment` returns and
    masks 1 to 3 are those of `segment_candidates`. A logit is positive inside
    the object.

    # Returns
    Logits of shape `(4, H, W)`, scores of shape `(4,)`, and the clipped
    low-resolution logits of shape `(4, 256, 256)`.
    """
    model, features = encoding
    coordinates, labels = build_prompt(points, labels, box, features.size)
    sparse = model.point_encoder((coordinates, labels))
    dense = build_dense(model, mask)
    tensors = (features.image_embed, features.high_res_0, features.high_res_1)
    inputs = (*tensors, sparse, dense, features.image_pe)
    masks, scores, _, _ = model.mask_decoder(inputs)
    # The decoder works on a batch of one image; the results drop that axis.
    masks, scores = masks[0], scores[0]
    upscaled = upscale_masks(masks, features.size)
    return upscaled, scores, jp.clip(masks, -32.0, 32.0)


def build_prompt(points, labels, box, size):
    coordinates, categories = [], []
    if box is not None:
        corners = transform_boxes(box, size).reshape(-1, 2)
        coordinates.append(corners)
        categories.append(jp.array([2.0, 3.0]))
    if points is not None:
        coordinates.append(transform_coords(points, size))
        categories.append(jp.asarray(labels, jp.float32))
    coordinates.append(jp.zeros((1, 2)))
    categories.append(jp.array([-1.0]))
    coordinates = jp.concatenate(coordinates, axis=0)
    categories = jp.concatenate(categories, axis=0)
    return coordinates[None], categories[None]


def build_dense(model, mask):
    if mask is None:
        zeros = jp.zeros((1, MASK_INPUT, MASK_INPUT, 1), jp.float32)
        _, dense = model.mask_downscaling(zeros)
    else:
        shape = (1, MASK_INPUT, MASK_INPUT, 1)
        mask = jp.asarray(mask, jp.float32).reshape(shape)
        dense, _ = model.mask_downscaling(mask)
    return dense


def upscale_masks(masks, size):
    channels_last = jp.transpose(masks, (1, 2, 0))
    resized = paz.image.resize(channels_last, size, "linear", False)
    return jp.transpose(resized, (2, 0, 1))


def segment_candidates(encoding, points=None, labels=None, box=None, mask=None):
    """Segments the three objects that an ambiguous prompt could describe.

    Takes the arguments of `segment`. The masks are not sorted by score.

    # Returns
    Boolean masks of shape `(3, H, W)` and their scores of shape `(3,)`.
    """
    masks, scores, _ = decode(encoding, points, labels, box, mask)
    # Masks 1 to 3 are the decoder's candidates for an ambiguous prompt.
    return masks[1:] > 0.0, scores[1:]
