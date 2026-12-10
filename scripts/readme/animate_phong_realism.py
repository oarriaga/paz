import argparse

from animation import write_gif
from dither import dither_frames
from gallery_phong_realism import render_levels, label, LABELS


def draw_frames(H, W):
    frames = render_levels((H, W))
    return [label(*pair) for pair in zip(frames, LABELS)]


if __name__ == "__main__":
    description = "Animate the README Phong realism levels"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--output", default="phong_realism.gif")
    args = parser.parse_args()
    frames = dither_frames(draw_frames(args.height, args.width))
    write_gif(frames, args.output, fps=1)
