# Emotion classification from "Real-time Convolutional Neural Networks for
# Emotion and Gender Classification" (arXiv:1710.07557), drawn on the
# portrait passed with `--image`.
import argparse

import numpy as np
import paz
import paz.utils.plot as plot

from style import GROUND, CORAL, TEAL, INK, to_uint8, to_float
from style import draw_tagged_box


def draw_emotion(photo, H, W):
    photo = np.asarray(paz.image.resize(photo, (H, H)))
    detect = paz.applications.DetectMiniXceptionFER(draw=False)
    classify = paz.applications.ClassifyMiniXceptionFER()
    names = paz.datasets.labels("FER")
    boxes, labels, scores = detect(photo)
    image = photo
    for box, label, score in zip(boxes, labels, scores):
        message = f"{names[int(label)]} {100 * float(score):.0f}%"
        image = draw_tagged_box(image, box, message, to_uint8(CORAL))
    # The same crop the detector classifies, to show every class score.
    probabilities = np.asarray(classify(paz.image.crop(photo, boxes[0])))
    print(dict(zip(names, np.round(probabilities, 3))))
    chart = draw_chart(probabilities, names, (H, W - H))
    return np.concatenate([image, chart], axis=1)


def draw_chart(probabilities, names, shape):
    H, W = shape
    figure, axis = plot.subplots(figsize=(W / 100, H / 100), dpi=100)
    figure.set_facecolor(to_float(GROUND))
    axis.set_facecolor(to_float(GROUND))
    colors = [to_float(TEAL)] * len(names)
    colors[int(np.argmax(probabilities))] = to_float(CORAL)
    positions = np.arange(len(names))[::-1]
    axis.barh(positions, probabilities, color=colors, height=0.7)
    axis.set_yticks(positions, names, fontsize=22, color=to_float(INK))
    axis.set_xlim(0.0, 1.0)
    axis.set_xticks([])
    for side in ["top", "right", "bottom", "left"]:
        axis.spines[side].set_visible(False)
    axis.tick_params(left=False)
    figure.subplots_adjust(left=0.32, right=0.95, top=0.92, bottom=0.08)
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())[..., :3]


if __name__ == "__main__":
    description = "Draw the README emotion classification research image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--output", default="research_emotion.png")
    args = parser.parse_args()
    image = draw_emotion(paz.image.load(args.image), args.height, args.width)
    paz.image.write(args.output, image)
