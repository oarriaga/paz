from PIL import Image


def write_webp(frames, path, fps=12):
    """Writes uint8 RGB `frames` to `path` as a looping animated WebP.

    Unlike a GIF it keeps full color, so smooth shading shows neither
    palette bands nor dither grain.
    """
    images = [Image.fromarray(frame) for frame in frames]
    kwargs = dict(save_all=True, append_images=images[1:], loop=0)
    kwargs.update(lossless=False, quality=90, method=6)
    images[0].save(path, duration=int(1000 / fps), **kwargs)
