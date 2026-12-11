# Omniglot (https://github.com/brendenlake/omniglot), MIT License. Trains
# the network of `examples/prototypical_networks` briefly with its settings.
import argparse
import time
from functools import partial

import jax.numpy as jp
import keras
import numpy as np
import paz
from paz.datasets import omniglot
from paz.models.classification import ProtoEmbedding, ProtoNet

from style import GROUND, CORAL, TEAL, DANDELION, INK, GALLERY_SIZE
from style import downsample, tile_panels, to_uint8, draw_tag

SHAPE = (28, 28, 1)


def draw_episode(RNG, num_steps, num_ways, num_queries, H, W):
    embed = train(RNG, num_steps)
    data = omniglot.load("test", SHAPE[:2], flat=True)
    args = RNG, data, num_ways, 1, num_queries
    (support, _), (queries, labels) = omniglot.sample_between_alphabet(*args)
    predictions = classify(embed, support, queries, num_ways, num_queries)
    print(f"{np.sum(predictions == labels)} of {len(labels)} queries right")
    colors = [CORAL, TEAL, DANDELION, INK]
    panels = []
    for image, color in zip(support, colors):
        panels.append(draw_character(image, color))
    panels[0] = draw_tag(panels[0], "support", (4, 4), to_uint8(INK), 0.8)
    # Shuffling keeps the query grid from lining up with the support row.
    for arg in RNG.permutation(len(queries)):
        panels.append(draw_character(queries[arg], colors[predictions[arg]]))
    panels = tile_panels(np.stack(panels), (1 + num_queries, num_ways))
    return downsample(paz.image.normalize(panels), (H, W))


def train(RNG, num_steps):
    episode = (60, 5, 5)
    embed = ProtoEmbedding(SHAPE, 4)
    model = ProtoNet(embed, *episode, SHAPE)
    loss = "sparse_categorical_crossentropy"
    model.compile(keras.optimizers.Adam(0.001), loss, jit_compile=True)
    data = omniglot.load("train", SHAPE[:2], True)
    sample = partial(omniglot.sample_between_alphabet, RNG, data, *episode)
    sequence = omniglot.Generator(sample, *episode, SHAPE, num_steps)
    start = time.time()
    model.fit(sequence, epochs=1, verbose=2)
    print(f"trained {num_steps} episodes in {time.time() - start:.0f} s")
    return embed


def classify(embed, support, queries, num_ways, num_queries):
    model = ProtoNet(embed, num_ways, 1, num_queries, SHAPE)
    support = support.reshape(num_ways, 1, *SHAPE)
    queries = queries.reshape(num_ways, num_queries, *SHAPE)
    inputs = {"support": support, "queries": queries}
    return np.argmax(model.predict(inputs, verbose=0), axis=-1)


def draw_character(image, color):
    # Strokes are dark on white, so ink takes the place of the dark pixels.
    intensity = paz.image.resize(image.reshape(*SHAPE[:2], 1), (144, 144))
    intensity = intensity.reshape(144, 144, 1)
    image = intensity * GROUND + (1.0 - intensity) * INK
    canvas = jp.ones((160, 160, 3)) * color
    canvas = canvas.at[8:152, 8:152].set(image)
    return paz.to_numpy(paz.image.denormalize(jp.clip(canvas, 0.0, 1.0)))


if __name__ == "__main__":
    description = "Draw the README prototypical networks gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--output", default="gallery_protonet.png")
    args = parser.parse_args()
    keras.utils.set_random_seed(args.seed)
    RNG = np.random.default_rng(args.seed)
    args = RNG, args.num_steps, 4, 2, args.height, args.width
    paz.image.write(parser.parse_args().output, draw_episode(*args))
