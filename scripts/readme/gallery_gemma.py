# COCO val2017 image 291791, CC BY 2.0
import argparse
import textwrap

import jax
import numpy as np
import paz
import paz.utils.plot as plot
from paz.models import Gemma4
from paz.models.foundation.gemma4.pretrained import resolve_dir
from paz.models.foundation.gemma4.pretrained import load_vision_encoder

from style import GROUND, DANDELION, CORAL, INK, GALLERY_SIZE
from style import load_coco_photo, to_float


def draw_answer(photo, question, H, W):
    model_dir = resolve_dir("gemma4_2b", None)
    models = build_models_with_cpu_vision(model_dir)
    options = {"models_path": model_dir, "models": models}
    describe = paz.applications.DescribeImageGemma4("gemma4_2b", 96, **options)
    answer = describe(photo, question).strip()
    figure, axes = plot.subplots(1, 2, figsize=(W / 100, H / 100), dpi=100)
    figure.set_facecolor(to_float(INK))
    axes[0].set_position([0.04, 0.53, 0.42, 0.42])
    axes[1].set_position([0.0, 0.0, 1.0, 1.0])
    for axis in axes:
        axis.set_axis_off()
    axes[0].imshow(np.asarray(photo))
    draw_dialogue(axes[1], question, answer)
    return figure


def build_models_with_cpu_vision(model_dir):
    # As `examples/gemma4/demo_image.py`: the bf16 language model takes the
    # GPU and the float32 vision encoder, which does not fit beside it on a
    # 16 GB GPU, runs on the CPU.
    models = Gemma4("gemma4_2b", models_path=model_dir)
    with jax.default_device(jax.devices("cpu")[0]):
        vision_encoder = load_vision_encoder(model_dir)
    return models._replace(vision_encoder=vision_encoder)


def draw_dialogue(axis, question, answer):
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    font = {"family": "monospace", "fontsize": 17, "va": "top"}
    prompt = "\n".join(textwrap.wrap(question, 18))
    axis.text(0.5, 0.94, "you>", color=to_float(DANDELION), **font)
    axis.text(0.5, 0.88, prompt, color=to_float(GROUND), **font)
    answer = "\n".join(textwrap.wrap(answer, 40))
    axis.text(0.04, 0.45, "gemma>", color=to_float(CORAL), **font)
    axis.text(0.04, 0.39, answer, color=to_float(GROUND), **font)


if __name__ == "__main__":
    description = "Draw the README Gemma 4 gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    question = "Describe this photo in one sentence."
    parser.add_argument("--question", default=question)
    parser.add_argument("--output", default="gallery_gemma.png")
    args = parser.parse_args()
    args = load_coco_photo(291791), args.question, args.height, args.width
    figure = draw_answer(*args)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    paz.image.write(parser.parse_args().output, image)
