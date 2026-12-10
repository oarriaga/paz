import argparse
import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz

from animation import write_gif
from dither import dither_frames
from style import BORDER, GROUND, INK, downsample, tile_panels, to_uint8

# Renders posterior samples written by examples/bayesian_inverse_graphics,
# run in order: optimize_scene, optimize_bijectors, extract_features and
# learn_concept. `--scene` is the SCENE-OPTIMIZATION directory and `--shot`
# the CONCEPT-*/SHOT-* directory with the MCMC trace of learn_concept.
EXAMPLE = Path(__file__).parents[2] / "examples/bayesian_inverse_graphics"
sys.path.insert(0, str(EXAMPLE))
import observation_model as example  # noqa: E402

# Both panels show the central 1 / ZOOM of the camera view.
ZOOM = 1.5


def animate_posterior(scene, shot, H, num_samples, seed):
    sample_shape = (H // 2, 2 * H // 3)
    grid_shape = (2 * sample_shape[0] + BORDER, 2 * sample_shape[1] + BORDER)
    observed = load_observation(shot, grid_shape)
    render = build_render(scene, (2 * sample_shape[0], 2 * sample_shape[1]))
    samples = []
    for sample in draw_samples(shot, num_samples, seed):
        samples.append(downsample(render(sample)[0], sample_shape))
    empty = jp.array(to_uint8(GROUND), jp.uint8)
    cells = [jp.broadcast_to(empty, samples[0].shape)] * 4
    frames = []
    for sample_arg, sample in enumerate(samples):
        cells[sample_arg % 4] = sample
        grid = label(tile_panels(jp.stack(cells), (2, 2)), "posterior samples")
        frames.append(tile_panels(jp.stack([observed, grid]), (1, 2)))
    return frames


def load_observation(shot, shape):
    parameters = json.load(open(Path(shot) / "parameters.json"))
    H, W = shape
    load_shape = (int(ZOOM * H), int(ZOOM * W))
    args = parameters["dataset_name"], parameters["split"], load_shape
    dataset = paz.datasets.fsclvr.load(*args)
    image = dataset[parameters["concept"]][parameters["shot_arg"]][0]
    y_min = (load_shape[0] - H) // 2
    x_min = (load_shape[1] - W) // 2
    image = image[y_min:y_min + H, x_min:x_min + W]
    return label(paz.image.denormalize(image), "observation")


def build_render(scene, shape):
    floor = pickle.load(open(Path(scene) / "floor.pkl", "rb"))
    lights = pickle.load(open(Path(scene) / "lights.pkl", "rb"))
    metadata = paz.datasets.fsclvr.parse_metadata("plain")
    origin = jp.array(metadata["camera_origin"])
    pose = paz.SE3.view_transform(origin, jp.zeros(3), jp.array([0, 1.0, 0]))
    y_fov = metadata["y_FOV"]
    intrinsics = paz.graphics.camera.compute_intrinsics(y_fov, *shape)
    intrinsics = intrinsics.at[:2, :2].multiply(ZOOM)
    args = shape, intrinsics, pose, lights, True
    render = example.build_render_function(*args)
    return jax.jit(example.build_observation_model(render, floor))


def draw_samples(shot, num_samples, seed):
    trace = pickle.load(open(Path(shot) / "trace.pkl", "rb"))
    num_chains, num_draws = trace["theta"].shape
    random = np.random.default_rng(seed)
    chains = random.integers(0, num_chains, num_samples)
    draws = random.integers(0, num_draws, num_samples)
    for chain, draw in zip(chains, draws):
        yield {name: value[chain, draw] for name, value in trace.items()}


def label(panel, message):
    panel = paz.to_numpy(panel)
    return paz.draw.text(panel, message, (10, 26), 0.7, to_uint8(INK), 1)


if __name__ == "__main__":
    description = "Animate the README Bayesian inverse graphics highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--shot", required=True)
    parser.add_argument("--height", type=int, default=236)
    parser.add_argument("--num_samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--output", default="bayesian_inverse_graphics.gif")
    args = parser.parse_args()
    roots = args.scene, args.shot, args.height
    frames = animate_posterior(*roots, args.num_samples, args.seed)
    write_gif(dither_frames(frames), args.output, 3)
