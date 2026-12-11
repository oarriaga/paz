import numpy as np
from PIL import Image


def dither_frames(frames):
    """Dithers uint8 RGB `frames` to one shared 128 color palette.

    A shared palette keeps static regions identical across frames, and
    the dither removes the shading bands of plain quantization.
    """
    kwargs = dict(palette=build_palette(frames))
    kwargs.update(dither=Image.Dither.FLOYDSTEINBERG)
    dithered = []
    for frame in frames:
        image = Image.fromarray(np.asarray(frame)).quantize(**kwargs)
        dithered.append(np.asarray(image.convert("RGB")))
    return dithered


def build_palette(frames):
    frames = [np.asarray(frame) for frame in frames]
    samples = np.concatenate(frames[:: max(1, len(frames) // 8)], axis=0)
    return Image.fromarray(samples).quantize(colors=128, dither=0)
