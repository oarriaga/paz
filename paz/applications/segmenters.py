"""Promptable image-segmentation applications built on SAM 2.

Each factory returns a callable that takes an image plus point, box, or mask
prompts and returns the selected masks and their predicted quality. The heavy
image encoder is jitted once (its input is a fixed 1024x1024), so peak memory
stays bounded; preprocessing and the light prompt decoder run eagerly because
their shapes vary per call.
"""
import numpy as np
import jax

import paz
from paz.models.foundation.sam2 import image as sam2_image
from paz.backend.draw import overlay_masks

BACKGROUND = (0, 0, 0)
FOREGROUND = (30, 144, 255)


def SAM(model, multimask, draw):
    encoder = jax.jit(model.image_encoder.__call__)
    model = model._replace(image_encoder=encoder)
    if draw is None:
        draw = overlay_best_mask

    def call(image, points=None, labels=None, box=None, mask=None):
        encoding = sam2_image.encode(model, image)
        prompt = points, labels, box, mask
        if multimask:
            masks, scores = sam2_image.segment_candidates(encoding, *prompt)
        else:
            mask, score = sam2_image.segment(encoding, *prompt)
            masks, scores = np.expand_dims(mask, 0), np.expand_dims(score, 0)
        return np.array(masks), np.array(scores)

    if not callable(draw):
        return call

    def call_and_draw(image, **prompts):
        masks, scores = call(image, **prompts)
        return masks, scores, draw(image, masks, scores)

    return call_and_draw


def overlay_best_mask(image, masks, scores):
    best = int(np.argmax(scores))
    colors = [BACKGROUND, FOREGROUND]
    return overlay_masks(image, masks[best].astype("int32"), colors)


def SAMHieraTiny2(multimask=True, draw=None):
    """Builds a SAM 2 Hiera Tiny promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraTiny2(), multimask, draw)


def SAMHieraSmall2(multimask=True, draw=None):
    """Builds a SAM 2 Hiera Small promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraSmall2(), multimask, draw)


def SAMHieraBasePlus2(multimask=True, draw=None):
    """Builds a SAM 2 Hiera Base+ promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraBasePlus2(), multimask, draw)


def SAMHieraLarge2(multimask=True, draw=None):
    """Builds a SAM 2 Hiera Large promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraLarge2(), multimask, draw)


def SAMHieraTiny21(multimask=True, draw=None):
    """Builds a SAM 2.1 Hiera Tiny promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraTiny21(), multimask, draw)


def SAMHieraSmall21(multimask=True, draw=None):
    """Builds a SAM 2.1 Hiera Small promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraSmall21(), multimask, draw)


def SAMHieraBasePlus21(multimask=True, draw=None):
    """Builds a SAM 2.1 Hiera Base+ promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraBasePlus21(), multimask, draw)


def SAMHieraLarge21(multimask=True, draw=None):
    """Builds a SAM 2.1 Hiera Large promptable image segmenter.

    # Arguments
    - `multimask`: If `True` the callable returns every candidate mask after
      the first one, otherwise only the first one.
    - `draw`: `None` overlays the highest scoring mask on the image. A callable
      is called as `draw(image, masks, scores)`. Any other value, such as
      `False`, disables drawing.

    # Returns
    Callable `segment(image, points=None, labels=None, box=None, mask=None)`.
    Without drawing it returns `(masks, scores)`, with `masks` a boolean array
    of shape `(num_masks, H, W)` at the input image size. With drawing the
    prompts are keyword arguments and it returns `(masks, scores, drawn)`.
    """
    return SAM(paz.models.SAMHieraLarge21(), multimask, draw)
