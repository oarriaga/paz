import argparse
from pathlib import Path

import jax.numpy as jp
import numpy as np
import paz
from paz.datasets import clevrpose

from animation import write_gif
from dither import dither_frames
from style import BORDER, downsample, tile_panels, to_uint8, GROUND

# Animates the front-camera traces of examples/zero_shot_scene_reconstruction,
# run first: reconstruct_with_shapes.py, then reconstruct_with_meshes.py.
SHAPE_STAGES = ["scene_trace", "material_trace", "shape_trace"]


def animate_reconstruction(shapes, meshes, concept_arg, W, num_hold):
    panel_W = (W - BORDER) // 2
    panel_shape = (3 * panel_W // 4, panel_W)
    observed = paz.image.normalize(clevrpose.load(concept_arg)[0].image)
    target = label(downsample(observed, panel_shape), "target")
    frames = []
    for path, step in select_shape_steps(shapes, 6):
        message = f"spheres, step {step}"
        frames.append(draw_frame(target, path, message, panel_shape))
    frames += [frames[-1]] * num_hold
    for path, step in select_mesh_steps(meshes, 18):
        message = f"meshes, step {step}"
        frames.append(draw_frame(target, path, message, panel_shape))
    return frames + [frames[-1]] * num_hold


def select_shape_steps(shapes, num_per_stage):
    selected, offset = [], 0
    for stage in SHAPE_STAGES:
        paths = sorted((Path(shapes) / stage).glob("trace_*.png"))
        for arg in select_args(len(paths), num_per_stage):
            selected.append((paths[arg], offset + arg))
        offset = offset + len(paths)
    return selected


def select_mesh_steps(meshes, num_frames):
    paths = sorted((Path(meshes) / "mesh_trace").glob("trace_*.png"))
    selected = []
    for arg in select_args(len(paths), num_frames):
        selected.append((paths[arg], int(paths[arg].stem.split("_")[1])))
    return selected


def select_args(num_paths, num_frames):
    args = np.geomspace(1, num_paths, num_frames) - 1
    return np.unique(args.astype(int))


def draw_frame(target, path, message, panel_shape):
    image = paz.image.normalize(paz.image.load(path))
    estimate = label(downsample(image, panel_shape), message)
    return tile_panels(jp.stack([target, estimate]), (1, 2))


def label(panel, message):
    panel = paz.to_numpy(panel)
    color = to_uint8(GROUND)
    return paz.draw.text(panel, message, (10, 26), 0.7, color, 1)


if __name__ == "__main__":
    description = "Animate the README zero-shot reconstruction highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--shapes_root", required=True)
    parser.add_argument("--meshes_root", required=True)
    parser.add_argument("--concept_arg", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num_hold", type=int, default=8)
    parser.add_argument("--output", default="zero_shot_reconstruction.gif")
    args = parser.parse_args()
    roots = args.shapes_root, args.meshes_root, args.concept_arg
    frames = animate_reconstruction(*roots, args.width, args.num_hold)
    write_gif(dither_frames(frames), args.output)
