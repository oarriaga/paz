from PIL import Image


def write_gif(frames, path, fps=12):
    """Writes uint8 RGB `frames` to `path` as a looping GIF."""
    images = [Image.fromarray(frame) for frame in frames]
    images = [image.quantize(colors=128, dither=0) for image in images]
    kwargs = dict(save_all=True, append_images=images[1:], loop=0)
    images[0].save(path, duration=int(1000 / fps), optimize=True, **kwargs)
