# FERPlus faces: the FER2013 images (Kaggle) with the labels of
# github.com/microsoft/FERPlus. Only the mean face and the eigenfaces of
# `examples/eigenfaces` are drawn, never an individual face.
import argparse
import sys
from pathlib import Path

import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, CORAL, TEAL, INK, GALLERY_SIZE
from style import downsample, tile_panels, draw_tag, to_uint8
from tile_foundation import color_ramp

sys.path.append(str(Path(__file__).parents[2] / "examples/eigenfaces"))
import eigenfaces


def draw_eigenfaces(num_rows, num_cols, H, W):
    images, _ = paz.datasets.load("FERPlus", split="train")
    state = eigenfaces.build(jp.array(images, jp.float32), 0.95)
    mean = eigenfaces.mean_face(state)[..., 0] / 255.0
    panels = [draw_panel(mean, [INK, GROUND])]
    panels[0] = draw_tag(panels[0], "mean", (6, 6), to_uint8(INK), 0.8)
    for vector in state.eigenfaces[:num_rows * num_cols - 1]:
        face = vector.reshape(state.face_shape[:2])
        face = 0.5 + 0.5 * face / jp.max(jp.abs(face))
        panels.append(draw_panel(face, [TEAL, GROUND, CORAL]))
    panels = tile_panels(np.stack(panels), (num_rows, num_cols))
    return downsample(paz.image.normalize(panels), (H, W))


def draw_panel(face, colors):
    face = paz.image.resize(face[..., None], (160, 160), "cubic", True)
    face = color_ramp(jp.clip(face[..., 0], 0.0, 1.0), colors)
    return paz.to_numpy(paz.image.denormalize(face))


if __name__ == "__main__":
    description = "Draw the README eigenfaces gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_eigenfaces.png")
    args = parser.parse_args()
    image = draw_eigenfaces(3, 4, args.height, args.width)
    paz.image.write(args.output, image)
