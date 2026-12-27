"""Interactively segment multiple objects in an image with SAM 2.1.

The image is encoded once with a jitted encoder, then each prompt runs the
light mask decoder.
"""
import os
import argparse

import numpy as np
import jax
from keras.utils import get_file

import paz
from paz.models.foundation.sam2 import image as sam2_image
from prompt_selector import PromptSelector

MAX_NUM_WARMUP_POINTS = 5


def fetch_image():
    URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
    path = get_file("sam2_cats.jpg", URL, cache_subdir="paz/examples/sam2")
    return paz.image.load(path)


def enable_compilation_cache():
    path = os.path.expanduser("~/.cache/paz/sam2_jax_cache")
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)


def jit_image_encoder(model):
    encoder = jax.jit(model.image_encoder.__call__)
    return model._replace(image_encoder=encoder)


def warmup_decoder(encoding):
    for num_points in range(1, MAX_NUM_WARMUP_POINTS + 1):
        points = [(0, 0)] * num_points
        labels = [1] * num_points
        sam2_image.segment_candidates(encoding, points, labels)
    sam2_image.segment_candidates(encoding, box=(0, 0, 1, 1))


def segment_classes(encoding, image, class_prompts):
    class_map = np.zeros(image.shape[:2], np.int32)
    colors = [(0, 0, 0)]
    for class_prompt in class_prompts:
        prompt = class_prompt.points, class_prompt.labels, class_prompt.box
        masks, scores = sam2_image.segment_candidates(encoding, *prompt)
        best_mask = np.array(masks[int(np.argmax(scores))])
        class_map[best_mask] = len(colors)
        colors.append(class_prompt.color)
    return paz.draw.overlay_masks(image, class_map, colors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None)
    parser.add_argument("--output", default="sam2_mask.png")
    args = parser.parse_args()

    enable_compilation_cache()
    image = paz.image.load(args.image) if args.image else fetch_image()
    model = jit_image_encoder(paz.models.SAMHieraSmall21())
    encoding = sam2_image.encode(model, image)
    print("Warming SAM prompt decoder...")
    warmup_decoder(encoding)
    segment_prompts = paz.partial(segment_classes, encoding, image)
    selector = PromptSelector(image, segment_prompts)
    result = selector.run()
    paz.image.write(args.output, result)
    print("saved", args.output)
